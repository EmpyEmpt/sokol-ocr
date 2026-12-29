//! Resolve named configurations beside the installed executable once per process.

use super::super::{Args, Result};
#[cfg(target_os = "macos")]
use {
    serde_json::Value,
    sha2::{Digest, Sha256},
    sokol_ocr::Compute,
    std::{
        fs::File,
        io::{self, Read},
        path::Path,
    },
};

#[cfg(not(target_os = "macos"))]
pub(crate) fn apply(_: &mut Args) -> Result<()> {
    Err("--page, --crop and --fast-rows require macOS with Core ML".into())
}

// The bundle may contain both 8K and 16K readers with the same filenames.
// Check only selected runtime files against the recording made at build time.
// Never open a path taken from a receipt or require its copyright files here.
#[cfg(target_os = "macos")]
fn check(root: &Path, hashes: &Value, name: &str) -> Result<()> {
    let path = root.join(name);
    let Some(expected) = hashes.get(name).and_then(Value::as_str) else {
        return Err(format!("Missing profile entry for {}", path.display()).into());
    };
    let mut source = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !source.metadata()?.is_file() {
        return Err(format!("Expected a regular file at {}", path.display()).into());
    }
    let mut sha = Sha256::new();
    io::copy(&mut source, &mut sha)?;
    if format!("{:x}", sha.finalize()) != expected {
        return Err(format!(
            "Packaged file differs from SokolBuild.json at {}",
            path.display()
        )
        .into());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn graph(root: &Path, hashes: &Value, prefix: &str) -> Result<()> {
    for name in [
        "Manifest.json",
        "Data/com.apple.CoreML/model.mlmodel",
        "Data/com.apple.CoreML/weights/weight.bin",
    ] {
        check(root, hashes, &format!("{prefix}{name}"))?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(crate) fn apply(args: &mut Args) -> Result<()> {
    if !matches!(args.device, Compute::Auto | Compute::CoreMl) {
        return Err("--page, --crop and --fast-rows require macOS with Core ML".into());
    }
    let exe = std::env::current_exe()?;
    let root = exe.parent().ok_or("Cannot locate the Sokol distribution")?;
    let file = File::open(root.join("SokolBuild.json")).map_err(
        |_| "Missing SokolBuild.json. Build the Mac edition with tools/build-best.py --v4",
    )?;
    let receipt: Value = serde_json::from_reader(file.take(4 * 1024 * 1024))?;
    let (packs, model, key) = if args.page {
        let (packs, key) = match receipt.get("page_packs").and_then(Value::as_str) {
            Some("SokolPacksWide") => ("SokolPacksWide", "wide_packs_sha256"),
            Some("SokolPacks") => ("SokolPacks", "packs_sha256"),
            _ => {
                return Err("This build lacks a page profile. Build with --v4 or --v4-wide".into());
            }
        };
        graph(
            &root.join("Document"),
            &receipt["document_sha256"],
            "Detector.mlpackage/",
        )?;
        graph(
            &root.join("DocumentReader"),
            &receipt["document_reader_sha256"],
            "sokol.mlpackage/",
        )?;
        args.dense_lines = Some(root.join("Document/Detector.mlpackage"));
        args.angles = true;
        args.document = true;
        args.document_read = true;
        args.dense_mix = true;
        (packs, "DocumentReader/sokol.mlpackage", key)
    } else {
        if !receipt["fast_rows_digest"].is_string() {
            return Err("This build lacks FastRows. Build with --v4 or --fast-rows".into());
        }
        graph(
            &root.join("FastRows.mlpackage"),
            &receipt["fast_rows_sha256"],
            "",
        )?;
        ("SokolPacks", "FastRows.mlpackage", "packs_sha256")
    };
    let packs = root.join(packs);
    let hashes = &receipt[key];
    check(&packs, hashes, "sources.json")?;
    for language in ["cjk", "indic", "rtl"] {
        check(&packs, hashes, &format!("sokol-{language}.json"))?;
        graph(&packs, hashes, &format!("sokol-{language}.mlpackage/"))?;
    }
    args.device = Compute::CoreMl;
    args.world_packs = Some(packs);
    args.model = Some(root.join(model));
    Ok(())
}
