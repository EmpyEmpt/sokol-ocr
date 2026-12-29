#!/bin/bash
# Build the embedded engine locally. Optionally stage a portable Swift package.
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: $0 [NEW-PACKAGE-DIRECTORY]" >&2
    exit 2
fi

package="$(cd "$(dirname "$0")" && pwd -P)"
if (( $# == 1 )); then
    if [[ -z "$1" || "$1" == -* || -e "$1" || -L "$1" ]]; then
        echo "Choose a new directory for the standalone Swift package." >&2
        exit 2
    fi
    mkdir -p "$(dirname "$1")"
    parent="$(cd "$(dirname "$1")" && pwd -P)"
    output="$parent/$(basename "$1")"
elif [[ -n "${SOKOL_PACKS_DIR:-}" ]]; then
    echo "For a packaged copy with language packs, pass a new output directory." >&2
    exit 2
fi

stage="$(mktemp -d "$package/.sokol-swift.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT
# Resolve caller-relative output, pack and Cargo paths before changing directory.
"$package/../c/build.sh" "$stage/c"
mv "$stage/c/libsokol_c.a" "$stage/libSokolC.a"
xcodebuild -create-xcframework \
    -library "$stage/libSokolC.a" -headers "$stage/c/include" \
    -output "$stage/SokolC.xcframework"

cd "$package"
# Keep the previous local binary until both slices and the XCFramework are ready.
if [[ -d SokolC.xcframework ]]; then
    mv SokolC.xcframework "$stage/old.xcframework"
fi
mv "$stage/SokolC.xcframework" .
if (( $# == 1 )); then
    mkdir "$output"
    cp -R Package.swift README.md Sources SokolC.xcframework "$output/"
    mv "$stage/c/Notices" "$stage/c/SokolBuild.json" "$output/"
    if [[ -d "$stage/c/SokolPacks" ]]; then
        mv "$stage/c/SokolPacks" "$output/"
    fi
fi
