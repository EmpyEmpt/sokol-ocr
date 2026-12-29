#!/usr/bin/env python3
"""Build a separate, verified Core ML primary for interactive Sokol reads."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path("Data/com.apple.CoreML")
WEIGHTS = DATA / "weights/weight.bin"
DEFAULT_WEIGHTS = HERE.parents[1] / "models/sokol.mlpackage" / WEIGHTS

# The interactive and packed primaries share the step 311500 weights.
# Pin each file independently so an unrelated checkpoint cannot slip in.
FILES = {
    Path("Manifest.json"): "18c72b1d2d7d311b952956550eb8dc266652e38f9f4c6b55b955e456939621f2",
    DATA / "model.mlmodel": "b6ef4720726249bbb1c7eb582ae56d47d91c7bd4ca8af0e261992c3b1afa5a0d",
    WEIGHTS: "12f16b876946215db21f88ee81df2e05b4a18b70c2e5251ece68810514b55e7f",
}


ROWS_FILES = {
    Path("Manifest.json"): "b004f2269c29ada9cb155c8d49eac1b8d477c183295439ba74b86bbe872aa4c0",
    DATA / "model.mlmodel": "fbe810474383d2d3438f6517f1de997daceba0ff2eb7ab6826da77abc1f37bb6",
    WEIGHTS: FILES[WEIGHTS],
}


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize(output: Path, weights: Path, *, rows: bool = False) -> None:
    if output.suffix != ".mlpackage":
        raise ValueError("Choose an output path ending in .mlpackage")
    if output.exists() or output.is_symlink():
        raise ValueError(f"{output} already exists. Choose a new output path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Validate exactly the bytes being published. A failed copy or checksum
    # leaves the caller's destination and the bundled primary untouched.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sokol-") as work:
        staged = Path(work) / output.name
        files = ROWS_FILES if rows else FILES
        directory = HERE / ("rows" if rows else "graph")
        for relative, expected in files.items():
            source = weights if relative == WEIGHTS else directory / relative.name
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if sha256(target) != expected:
                raise ValueError(f"Unexpected SHA-256 for {source}. Use the step 311500 files.")
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .mlpackage path")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="weight.bin from the shipped step 311500 primary (defaults to the repository copy)",
    )
    parser.add_argument(
        "--rows",
        action="store_true",
        help="use the macOS 13+ packed graph with widths 256, 512, 1024 and 2048",
    )
    args = parser.parse_args()
    try:
        materialize(args.output, args.weights, rows=args.rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()
