#!/usr/bin/env python3
"""Read one image and print Sokol JSON. Only Python's standard library is needed."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="PNG, JPEG, TIFF, WebP or - to read stdin")
    parser.add_argument("--binary", type=Path, help="use an existing sokol executable instead of Cargo")
    parser.add_argument("--text", action="store_true", help="print the transcript only")
    parser.add_argument("--overlay", metavar="NEW.png", help="draw line and word locations")
    parser.add_argument("--cpu", action="store_true", help="use the 16-language embedded CPU reader")
    parser.add_argument("--region", metavar="X,Y,W,H", help="read a rectangle in image pixels")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.image != "-" and not Path(args.image).is_file():
        parser.error(f"Image does not exist: {args.image}")

    if args.binary:
        binary = args.binary.expanduser().resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"Expected an executable: {binary}")
        command = [str(binary)]
    else:
        cargo = shutil.which("cargo")
        if not cargo:
            parser.error("Install Rust 1.95+ or pass --binary /path/to/sokol")
        command = [
            cargo, "run", "--manifest-path", str(root / "Cargo.toml"),
            "--release", "--quiet", "--locked", "--bin", "sokol", "--",
        ]

    if args.cpu or sys.platform != "darwin":
        command.extend(["--embedded", "--device", "cpu"])
    else:
        # Without a packaged executable Cargo has no adjacent model directory.
        packs = root / "models/v4/SokolPacks"
        if args.binary and (binary.parent / "SokolPacks").is_dir():
            packs = binary.parent / "SokolPacks"
        command.extend(["--world-packs", str(packs)])
    if not args.text:
        command.append("--json")
    if args.overlay:
        command.extend(["--overlay", args.overlay])
    if args.region:
        command.extend(["--region", args.region])
    command.extend(["--angles", "--", args.image])
    try:
        if os.name == "nt":
            # The Windows execv implementation joins arguments without quoting
            # spaces. Let subprocess construct the command line and wait for OCR.
            sys.exit(subprocess.run(command).returncode)
        os.execv(command[0], command)
    except OSError as exc:
        parser.exit(1, f"Could not start Sokol: {exc}\n")


if __name__ == "__main__":
    main()
