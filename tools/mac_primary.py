"""Build from an exported CPU and Core ML pair without changing checkout weights."""

import json
import re
import shutil
import struct
import zlib

import macos_resources as assets

ROOT = assets.ROOT
MODELS = {
    "cpu.json": ("sokol.bin",),
    "coreml.json": tuple("sokol.mlpackage/" + name for name in assets.PACK_FILES),
}


def copy(source, destination, expected=None):
    if not source.is_file() or source.resolve() != source:
        raise ValueError(f"Missing or linked build input: {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, destination)
    if expected is not None and assets.sha(destination) != expected:
        raise ValueError(f"Different file from export manifest: {source}")


def primary(source, expected, models):
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("--base-sha256 needs the full lowercase checkpoint SHA-256")
    step = None
    for manifest, files in MODELS.items():
        copy(source / manifest, models / manifest)
        record = assets.read(models / manifest)
        if (
            record["checkpoint_sha256"] != expected
            or type(record["step"]) is not int
            or (step is not None and step != record["step"])
            or record["files"].keys() != {"models/" + name for name in files}
            or any(
                not isinstance(d, str) or not re.fullmatch("[0-9a-f]{64}", d)
                for d in record["files"].values()
            )
        ):
            raise ValueError(f"Different checkpoint, step or file list in {manifest}")
        step = record["step"]
        for name in files:
            copy(source / name, models / name, record["files"]["models/" + name])

    # The normal Rust build also checks the CPU payload, alphabet and both manifests.
    alphabet = assets.read(ROOT / "training/alphabet.json")
    cpu = (models / "sokol.bin").read_bytes()
    if len(cpu) <= 32 or struct.unpack("<8s6I", cpu[:32]) != (
        b"SOKOLCNN",
        1,
        19,
        len(alphabet),
        step,
        zlib.crc32("".join(alphabet[1:]).encode()),
        zlib.crc32(cpu[32:]),
    ):
        raise ValueError("Incompatible primary CPU model")
    graph = (models / "sokol.mlpackage" / assets.PACK_FILES[1]).read_bytes()
    if (
        assets.coreml_metadata("sokol.step", str(step)) not in graph
        or assets.coreml_metadata(
            "sokol.alphabet", json.dumps(alphabet, ensure_ascii=False)
        )
        not in graph
    ):
        raise ValueError("Incompatible primary Core ML alphabet or step")
    if assets.coreml_metadata("sokol.mode", "mask-rowslice") in graph and (
        b"mask-rowslice" not in (ROOT / "native/coreml.m").read_bytes()
        or b"sokol_coreml_row_widths" not in (ROOT / "src/coreml.rs").read_bytes()
    ):
        raise ValueError(
            "This checkout does not support a variable-width Core ML primary"
        )
    for name, digest in assets.primary_credits(source, record).items():
        copy(source / name, models / "PrimaryTraining" / name, digest)


def stage(dest, directory, expected):
    """Copy the small source tree and paired model, reusing read-only assets and Cargo caches."""
    dest.mkdir()
    models = dest / "models"
    primary(directory.resolve(), expected, models)
    for name in (
        "Cargo.toml",
        "Cargo.lock",
        "windows/gdi/Cargo.toml",
        "windows/gdi/src/lib.rs",
        "LICENSE",
        "THIRD_PARTY.md",
        "build.rs",
        ".cargo/config.toml",
        "tools/build-best.py",
        "tools/mac_primary.py",
        "tools/mac_document.py",
        "tools/mac_stream.py",
        "tools/macos_resources.py",
        "tools/package-macos.sh",
    ):
        copy(ROOT / name, dest / name)
    (dest / "tools/package-macos.sh").chmod(0o755)
    # Copy src/ physically so include_bytes!("../models/...") resolves here.
    # The interactive materializer must likewise see only this pair's weights.
    for name in ("src", "native", "tools/interactive", "tools/mac_probes", "third-party/core"):
        shutil.copytree(
            ROOT / name, dest / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in ("training", "docs", "tools/scene", "tools/world"):
        (dest / name).symlink_to(ROOT / name, target_is_directory=True)
    overrides = {"sokol.bin", "sokol.mlpackage", "PrimaryTraining", *MODELS}
    for path in (ROOT / "models").iterdir():
        if path.name not in overrides:
            (models / path.name).symlink_to(path, target_is_directory=path.is_dir())
    (ROOT / "target").mkdir(exist_ok=True)
    (dest / "target").symlink_to(ROOT / "target", target_is_directory=True)
