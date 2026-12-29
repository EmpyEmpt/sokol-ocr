# Build Sokol on a Mac

For the shipping models, choose **V4**. A local build tunes CPU instructions and measures how different Core ML settings perform on this Mac. A universal build gives you a portable ZIP. Both use the same [weights](../MODEL_CARD.md) and [locked Rust dependencies](../Cargo.lock).

## Tools

- macOS 13 or later with Xcode Command Line Tools.
- Native Rust 1.95 or later with the `rust-docs` component for redistributable notices. On Apple silicon, use an arm64 terminal and Rust toolchain.
- Python 3.9 or later. No additional Python packages are needed.

Clone the repository and run the commands below from its root. The first Cargo build downloads dependencies. For an offline build with populated caches, set `CARGO_NET_OFFLINE=true`. No model download is needed.

```sh
git clone https://github.com/EmpyEmpt/sokol-ocr.git
cd sokol-ocr
rustup component add rust-docs
```

## Read a single image

```sh
python3 infer.py examples/fixtures/menu-2x.png --text
```

The [inference script](../infer.py) runs Cargo in release mode. Drop `--text` for JSON, or pass `--binary /path/to/sokol` to skip Cargo. For direct CLI use, build once.

```sh
cargo build --release --locked --bin sokol
target/release/sokol tools/world/prewarm.png --world-packs models/v4/SokolPacks --angles --json
```

The bare executable embeds the 16-language model. Supply the specialist directory for the other eight languages. The two build options below package it beside the executable and also include the wide CJK reader, short-row graph, page models, license notices and integrity data.

## Optimize for this Mac

```sh
dist="$(python3 -I tools/build-best.py --v4 --prewarm)"
"$dist/sokol" examples/fixtures/editor-2x.png --device coreml --json
printf '%s\n' '{"id":1,"path":"examples/fixtures/menu-2x.png"}' | "$dist/sokol-stream"
```

Build progress goes to stderr and the new output directory goes to stdout. By default the builder uses `build/`. To choose a destination, pass a **new** directory as the first argument. No GUI opens and no system service is installed.

- `sokol` is the regular CLI. Use it for individual reads, page mode and [incremental streams](quick-start.md#read-a-changing-window).
- `sokol-stream` is a launcher for **independent full-frame** JSON requests. It uses the configuration selected by local measurements. It checks the Mac model and OS build before starting. Rebuild if either changes.
- `sokol-prewarm` prepares the screen models in the current account’s cache using blank input. The optional `--prewarm` flag runs it once after the build. It does not keep a process alive. Move the package to its final location before preparing it.
- `MacProfile.json` records the hardware, startup costs, input fingerprints and choice. `SokolBuild.json` identifies the models. `SHA256SUMS` covers the directory contents at build time.

### What gets selected

The [calibrator](../tools/mac_stream.py) compares Auto against Core ML device policies and alternate graphs on the [same synthetic images](../tools/mac_probes/). It measures each pair twice in opposite orders, with three warm-up rounds and 21 timed rounds per pass. The four workloads have equal weight. A blank image and a multilingual sample guard against spurious text and routing changes.

A candidate must reproduce Auto’s text, geometry and language on these inputs, improve the combined latency by at least 5% in both passes and stay within the tail and per-page limits. The four-width graph also has to match confidence. Among near ties the builder can choose lower retained memory. Keeping Auto is a valid result. This local choice applies only to the launcher. Measure your own images before adopting it elsewhere.

## Distribute a universal build

```sh
rustup target add aarch64-apple-darwin x86_64-apple-darwin
out="$(python3 -I tools/build-best.py --v4 --universal)"
(cd "$out" && shasum -a 256 -c SHA256SUMS)
ditto -x -k "$out/Sokol-OCR-macOS-world.zip" "$out"
"$out/Sokol-OCR-world/sokol" --version
```

The universal package contains arm64 and x86_64 slices. The arm64 slice checks for SME2 support at runtime. There is no host-specific launcher. The default signature is ad hoc. Set `SOKOL_SIGN_IDENTITY` to a signing identity you control for your own build. Signing alone does not notarize a package. Keep the notices, receipt and model directories intact when distributing it.

## Other configurations

Omit `--v4` to build the earlier Native24 screen configuration without page models. Use `--embedded --device cpu` for the base reader alone. See the [C](../bindings/c/), [Swift](../bindings/swift/) and [Rust batch](../examples/region-batch.rs) examples for embedding. Run `python3 -I tools/build-best.py --help` for model overrides and digest requirements.
