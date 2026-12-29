#!/bin/bash
# Build a signed universal CLI archive. No installation, TCC changes or uploads.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd -P)"
if [[ ${1:-} != cli || $# -gt 3 || ( $# -eq 3 && $3 != --sme-router ) ]]; then
    echo "Usage: $0 cli [output-directory] [--sme-router]" >&2
    exit 2
fi
archive=Sokol-OCR-macOS
floor="$(python3 -I "$root/tools/macos_resources.py" --cli-target)"
unset SOKOL_LOCAL_CALIBRATION SOKOL_EXPECTED_MODEL_KEY SOKOL_BUILD_CALIBRATION
model_id="$(python3 -I "$root/tools/macos_resources.py" --model-id)"
if [[ -n "${SOKOL_PACKS_DIR:-}" ]]; then
    SOKOL_PACKS_DIR="$(cd "$SOKOL_PACKS_DIR" && pwd -P)"
    export SOKOL_PACKS_DIR
    archive="$archive-world"
fi
out=${2:-"$root/build"}
mkdir -p "$out"
out="$(cd "$out" && pwd -P)"
stage="$(mktemp -d "$out/.package.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT

target=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p "$target"
export CARGO_TARGET_DIR
CARGO_TARGET_DIR="$(cd "$target" && pwd -P)"
export MACOSX_DEPLOYMENT_TARGET=$floor
# Avoid leaking local source paths from panic locations into distributed images.
flags=${RUSTFLAGS:-}
flags=${CARGO_ENCODED_RUSTFLAGS:-${flags// /$'\x1f'}}
export CARGO_ENCODED_RUSTFLAGS="$flags${flags:+$'\x1f'}--remap-path-prefix=$HOME=/build"
cd "$root"
slices=()
metadata=(--expected-model "$model_id")
for arch in aarch64 x86_64; do
    triple=$arch-apple-darwin
    build=(build --release --jobs "${CARGO_BUILD_JOBS:-3}" --locked --target "$triple" -p sokol-ocr --bin sokol)
    if [[ "${3:-}" == --sme-router && "$arch" == aarch64 ]]; then
        build+=(--features=sme-router)
        metadata+=(--sme-slice "$CARGO_TARGET_DIR/$triple/release/sokol")
    fi
    cargo "${build[@]}"
    slices+=("$CARGO_TARGET_DIR/$triple/release/sokol")
done
item="$stage/Sokol-OCR${SOKOL_PACKS_DIR:+-world}"
mkdir -p "$item"
binary="$item/sokol"
cp "$root/docs/quick-start.md" "$item/README.md"
python3 -I "$root/tools/macos_resources.py" "${metadata[@]}" sokol-ocr "$item" \
    aarch64-apple-darwin x86_64-apple-darwin
xcrun lipo -create "${slices[@]}" -output "$binary"
codesign --force --options runtime --timestamp=none --identifier org.sokolocr.sokol \
    --sign "${SOKOL_SIGN_IDENTITY:--}" "$binary"
codesign --verify --strict --all-architectures "$binary"
xcrun lipo -archs "$binary"
xcrun otool -arch all -l "$binary" | awk '/minos / {print $0}'
ditto -c -k --norsrc --noextattr --noacl --keepParent "$item" "$stage/$archive.zip"
mv "$stage/$archive.zip" "$out/"
if [[ -z "${SOKOL_STAGING:-}" ]]; then
    shasum -a 256 "$out/$archive.zip"
fi
