#!/bin/bash
# Produce a universal macOS static library with its matching headers and notices.
set -euo pipefail

if (( $# != 1 )) || [[ -z "$1" || "$1" == -* ]]; then
    echo "Usage: $0 NEW-PACKAGE-DIRECTORY" >&2
    exit 2
fi
if [[ -e "$1" || -L "$1" ]]; then
    echo "Choose a new directory. Already present: $1" >&2
    exit 2
fi
mkdir -p "$(dirname "$1")"
parent="$(cd "$(dirname "$1")" && pwd -P)"
output="$parent/$(basename "$1")"
stage="$(mktemp -d "$parent/.sokol-c.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT

here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../.." && pwd -P)"
: "${CARGO_TARGET_DIR:=$here/target}"
mkdir -p "$CARGO_TARGET_DIR"
export CARGO_TARGET_DIR
CARGO_TARGET_DIR="$(cd "$CARGO_TARGET_DIR" && pwd -P)"
if [[ -n "${SOKOL_PACKS_DIR:-}" ]]; then
    SOKOL_PACKS_DIR="$(cd "$SOKOL_PACKS_DIR" && pwd -P)"
    export SOKOL_PACKS_DIR
fi
cd "$here"
export MACOSX_DEPLOYMENT_TARGET=12.0
# Rust panic locations can carry absolute paths even after stripping debug info.
flags="${RUSTFLAGS:-}"
flags="${CARGO_ENCODED_RUSTFLAGS:-${flags// /$'\x1f'}}"
flags+="${flags:+$'\x1f'}--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo"
export CARGO_ENCODED_RUSTFLAGS="$flags"$'\x1f'"--remap-path-prefix=$root=sokol-ocr"

targets=(aarch64-apple-darwin x86_64-apple-darwin)
resources="$root/tools/macos_resources.py"
model_id="$(python3 -I "$resources" --model-id)"
cargo build --release --locked --target "${targets[0]}" --target "${targets[1]}"
mkdir -p "$stage/include" "$stage/examples"
cp include/SokolC.h include/module.modulemap "$stage/include/"
cp examples/read-image.c "$stage/examples/"
cp README.md "$stage/"
xcrun lipo -create \
    "$CARGO_TARGET_DIR/${targets[0]}/release/libsokol_c.a" \
    "$CARGO_TARGET_DIR/${targets[1]}/release/libsokol_c.a" \
    -output "$stage/libsokol_c.a"

# This library has a smaller dependency graph than the CLI. Resolve notices
# against bindings/c/Cargo.lock for the slices that actually ship.
python3 -I "$resources" --runtime-only --expected-model "$model_id" sokol-ocr "$stage" "${targets[@]}"
python3 -I - "$resources" "$stage" <<'PY'
import json
from pathlib import Path
import runpy
import sys

assets = runpy.run_path(sys.argv[1])
stage = Path(sys.argv[2])
path = stage / "SokolBuild.json"
receipt = assets["read"](path)
notices = stage / "Notices"
assets["cargo_notices"](Path.cwd(), "sokol-c", receipt["targets"], notices)
receipt.pop("runtime_only")
receipt.update(product="sokol-c", cargo_lock_sha256=assets["sha"](Path("Cargo.lock")))
receipt["notices_sha256"] = {
    file.relative_to(stage).as_posix(): assets["sha"](file)
    for file in sorted(notices.rglob("*")) if file.is_file()
}
path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
mv "$stage" "$output"
trap - EXIT
