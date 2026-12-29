use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

fn read(path: &str) -> Vec<u8> {
    println!("cargo:rerun-if-changed={path}");
    fs::read(path).unwrap_or_else(|e| panic!("Reading {path}: {e}"))
}

// An interrupted conversion must fail the build, not silently change the
// recognition model when switching devices. Restrict paths to known assets.
fn verify_weights(alphabet: &[char]) {
    const CPU: &[&str] = &["models/sokol.bin"];
    const ML: &[&str] = &[
        "models/sokol.mlpackage/Manifest.json",
        "models/sokol.mlpackage/Data/com.apple.CoreML/model.mlmodel",
        "models/sokol.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
    ];
    let mut source = None;
    let mut key = Sha256::new();
    for (manifest, names) in [("models/cpu.json", CPU), ("models/coreml.json", ML)] {
        let doc: serde_json::Value =
            serde_json::from_slice(&read(manifest)).expect("Invalid export manifest");
        let step = doc["step"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .expect("Invalid model step");
        let hash = doc["checkpoint_sha256"]
            .as_str()
            .expect("Missing checkpoint digest");
        assert!(
            hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit()),
            "Invalid checkpoint digest"
        );
        let files = doc["files"].as_object().expect("Missing model files");
        assert_eq!(files.len(), names.len(), "Unexpected model file count");
        let id = (step, hash.to_owned());
        if let Some(first) = source.replace(id.clone()) {
            assert_eq!(
                first, id,
                "Inconsistent OCR exports. Repack both devices from the same checkpoint."
            );
        }
        for &name in names {
            let bytes = read(name);
            let digest = format!("{:x}", Sha256::digest(&bytes));
            assert_eq!(files[name], digest, "Model file mismatch: {name}");
            key.update(digest);
            if name == CPU[0] {
                assert!(
                    bytes.len() > 32 && &bytes[..8] == b"SOKOLCNN",
                    "Invalid model header"
                );
                let field = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
                assert_eq!(
                    field(16) as usize,
                    alphabet.len(),
                    "Invalid model class count"
                );
                assert_eq!(field(20), step, "Model step mismatch");
                let symbols: String = alphabet[1..].iter().collect();
                assert_eq!(
                    field(24),
                    crc32fast::hash(symbols.as_bytes()),
                    "Decoder alphabet mismatch"
                );
                assert_eq!(
                    field(28),
                    crc32fast::hash(&bytes[32..]),
                    "Model payload mismatch"
                );
            }
        }
    }
    let (step, hash) = source.unwrap();
    println!("cargo:rustc-env=SOKOL_MODEL_STEP={step}");
    println!("cargo:rustc-env=SOKOL_CHECKPOINT={hash}");
    // Debugging a host app must not replace its optimized calibration.
    // Release clients with identical kernels can still share the decision.
    for setting in ["OPT_LEVEL", "CARGO_CFG_TARGET_FEATURE"] {
        key.update(setting);
        key.update(env::var(setting).unwrap_or_default());
    }
    for file in [
        "native/sokol.metal",
        "native/metal.m",
        "native/coreml.m",
        "src/backend.rs",
        "src/cpu.rs",
        "src/cpu/matmul.rs",
        "src/coreml.rs",
        "src/metal.rs",
        "src/engine.rs",
        "src/calibration.rs",
        "models/probe.u8",
    ] {
        key.update(Sha256::digest(read(file)));
    }
    let key = format!("{:x}", key.finalize());
    println!("cargo:rerun-if-env-changed=SOKOL_EXPECTED_MODEL_KEY");
    if let Ok(expected) = env::var("SOKOL_EXPECTED_MODEL_KEY") {
        assert_eq!(
            expected, key,
            "Model or runtime changed during calibration, rerun python3 -I tools/build-best.py --v4"
        );
    }
    println!("cargo:rustc-env=SOKOL_MODEL_KEY={key}");
}
fn read_alphabet(path: &str) -> Vec<char> {
    let alphabet: Vec<String> = serde_json::from_slice(&read(path))
        .unwrap_or_else(|e| panic!("Reading {path} as an alphabet: {e}"));
    assert!(
        alphabet.len() >= 2 && alphabet[0].is_empty() && alphabet[1] == " ",
        "classes 0 and 1 must be CTC blank and space"
    );
    let mut seen = std::collections::HashSet::new();
    let alphabet: Vec<char> = alphabet
        .iter()
        .enumerate()
        .map(|(i, label)| {
            if i == 0 {
                return '\0';
            }
            assert_eq!(label.chars().count(), 1, "invalid alphabet entry {i}");
            let ch = label.chars().next().unwrap();
            assert!(
                ch != '\0' && seen.insert(ch),
                "invalid or duplicate class {i}"
            );
            ch
        })
        .collect();
    alphabet
}

// Keep old SDKs and cross builds on the same portable implementation.
fn build_router() {
    println!("cargo:rustc-check-cfg=cfg(sokol_sme_router)");
    if env::var_os("CARGO_FEATURE_SME_ROUTER").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64")
    {
        return;
    }
    let file = "native/router_sme.cpp";
    println!("cargo:rerun-if-changed={file}");
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").opt_level(3);
    if !build.is_flag_supported("-mcpu=apple-m4").unwrap_or(false) {
        println!("cargo:warning=Apple M4 target unavailable, using the portable script classifier");
        return;
    }
    let result = build
        .flag("-mcpu=apple-m4")
        .flag("-fno-exceptions")
        .flag("-fno-rtti")
        .file(file)
        .try_compile("sokol_router_sme");
    match result {
        Ok(()) => println!("cargo:rustc-cfg=sokol_sme_router"),
        Err(e) => {
            println!("cargo:warning=SME2 unavailable, using the portable script classifier ({e})")
        }
    }
}

fn main() {
    build_router();
    println!("cargo:rerun-if-changed=build.rs");
    // A private model overlay can share a target directory with an older checkout.
    println!("cargo:rerun-if-env-changed=SOKOL_BUILD_INPUTS");
    // Also invalidate the compiled build script itself when its source mtime
    // predates the cached executable from a different checkout.
    if let Some(digest) = option_env!("SOKOL_BUILD_INPUTS") {
        assert!(digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_hexdigit()));
        println!("cargo:rustc-env=SOKOL_BUILD_INPUTS={digest}");
    }
    let alphabet = read_alphabet("training/alphabet.json");
    verify_weights(&alphabet);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(
        out.join("alphabet.rs"),
        format!("pub static ALPHABET: &[char] = &{alphabet:?};\n"),
    )
    .unwrap();

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // These packages travel separately. Always compare their vocabulary
        // with the decoder at load time, including in library-only builds.
        for (name, classes) in [("indic", 448), ("rtl", 448), ("cjk", 8192)] {
            let symbols = read_alphabet(&format!("training/{name}/alphabet.json"));
            assert_eq!(symbols.len(), classes, "{name} class count");
            assert_eq!(&symbols[..96], &alphabet[..96], "{name} ASCII prefix");
            assert!(
                symbols.iter().all(|ch| ch.len_utf16() == 1),
                "{name} labels must match the BMP dictionary format"
            );
            if name == "cjk" {
                const EXTENDED: &str = "training/han16/alphabet.json";
                assert_eq!(
                    format!("{:x}", Sha256::digest(read(EXTENDED))),
                    "ecec2c5f02ead80e6773760ff63f2845c95eb9a8aed113d40d7641f2acb1f4ea",
                    "unexpected extended CJK dictionary",
                );
                let extended = read_alphabet(EXTENDED);
                assert_eq!(extended.len(), 16384, "extended CJK class count");
                assert_eq!(&extended[..classes], &symbols, "extended CJK order");
                assert!(
                    extended[classes..]
                        .iter()
                        .all(|ch| ('一'..='鿿').contains(ch)),
                    "only BMP Han can extend the original CJK reader"
                );
                fs::write(
                    out.join("han16.rs"),
                    format!("pub(crate) const ALPHABET: &[char] = &{extended:?};\n"),
                )
                .unwrap();
            }
            fs::write(
                out.join(format!("{name}.rs")),
                format!("pub(crate) const ALPHABET: &[char] = &{symbols:?};\n"),
            )
            .unwrap();
        }
        let mut seen = std::collections::HashSet::new();
        // The optional scene model has its own ASCII vocabulary and EOS token.
        let scene: Vec<String> = serde_json::from_slice(&read("tools/scene/alphabet.json"))
            .expect("scene alphabet JSON");
        assert!(scene.len() == 95 && scene[0].is_empty());
        assert!(scene[1..].iter().all(|s| s.len() == 1
            && s.as_bytes()[0].is_ascii_graphic()
            && seen.insert(s.as_bytes()[0] as char)));
        fs::write(out.join("scene-symbols.bin"), scene.concat()).unwrap();

        let mut build = cc::Build::new();
        build
            .define("SOKOL_CLASSES", alphabet.len().to_string().as_str())
            .flag("-fobjc-arc")
            .flag("-fmodules")
            .flag("-fobjc-exceptions")
            .flag("-fobjc-arc-exceptions")
            .opt_level(3);
        for src in [
            "native/coreml.m",
            "native/metal.m",
            "native/world.m",
            "native/scene_detect.m",
            "native/dense.m",
        ] {
            println!("cargo:rerun-if-changed={src}");
            build.file(src);
        }
        if env::var_os("CARGO_FEATURE_CLI").is_some() {
            println!("cargo:rerun-if-changed=native/thumbnail.m");
            build.file("native/thumbnail.m");
            println!("cargo:rustc-link-lib=framework=ImageIO");
            println!("cargo:rustc-link-lib=framework=CoreGraphics");
        }
        println!("cargo:rerun-if-changed=native/coreml.h");
        // Rust links with -nodefaultlibs. Availability checks emitted by
        // Clang need its compiler runtime even in a pure Rust application.
        let compiler = build.get_compiler();
        let rt = compiler
            .to_command()
            .arg("-print-file-name=libclang_rt.osx.a")
            .output()
            .expect("query Clang runtime");
        let archive = PathBuf::from(String::from_utf8(rt.stdout).unwrap().trim());
        assert!(
            archive.is_file(),
            "Cannot locate Apple's Clang runtime. Select the Xcode command line tools."
        );
        build.compile("sokol_native");
        println!(
            "cargo:rustc-link-search=native={}",
            archive.parent().unwrap().display()
        );
        // Link the SDK runtime at the final executable. Bundling its
        // Catalyst objects in a static library breaks macOS XCFrameworks.
        println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
        for framework in ["Foundation", "CoreML", "CoreVideo", "Accelerate", "Metal"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
}
