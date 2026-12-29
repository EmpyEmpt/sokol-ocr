"""Package approved local document models alongside the CLI."""

import json
import re
import shutil

import macos_resources as assets


def inventory(root):
    files = {}
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected an unlinked local document directory")
    for item in sorted(root.rglob("*")):
        if item.is_symlink() or not (item.is_file() or item.is_dir()):
            raise ValueError("Only ordinary files and directories can be bundled")
        if item.is_file():
            files[item.relative_to(root).as_posix()] = assets.sha(item)
    return files


def verify(directory, approved):
    files = inventory(directory)
    if assets.packs_digest(files) != approved:
        raise ValueError("Document files differ from the approved digest")
    fixed = {"export.json", "training.json", "Notices/NOTICE"}
    fixed.update("Detector.mlpackage/" + name for name in assets.PACK_FILES)
    if not fixed.issubset(files) or any(
        not re.fullmatch(r"Notices/[a-zA-Z0-9._-]+", k) for k in files.keys() - fixed
    ):
        raise ValueError("Unexpected document model inventory or missing attribution")
    if not (directory / "Notices/NOTICE").read_bytes().strip():
        raise ValueError("Missing document training attribution")

    exported = assets.read(directory / "export.json")
    training = assets.read(directory / "training.json")
    if (
        not isinstance(exported, dict)
        or not isinstance(training, dict)
        or not isinstance(exported.get("checkpoint_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", exported["checkpoint_sha256"])
        or any(type(exported.get(k)) is not int or exported[k] < 1 for k in ("step", "size", "width"))
        or any(exported[k] != training.get(k) for k in ("checkpoint_sha256", "step"))
    ):
        raise ValueError("Inconsistent document checkpoint and training receipt")
    payload = {name: files["Detector.mlpackage/" + name] for name in assets.PACK_FILES}
    if payload != exported["files"]:
        raise ValueError("Detector weights do not match the export receipt")

    # Exact short protobuf metadata entries from the approved MLProgram export.
    # No protobuf or coremltools package is required on the deployment Mac.
    model = (directory / "Detector.mlpackage" / assets.PACK_FILES[1]).read_bytes()
    for name, value in (
        ("detector", "line-core-v1"),
        ("step", str(exported["step"])),
        ("checkpoint_sha256", exported["checkpoint_sha256"]),
    ):
        key = ("sokol." + name).encode()
        raw = value.encode()
        if b"\x0a" + bytes([len(key)]) + key + b"\x12" + bytes([len(raw)]) + raw not in model:
            raise ValueError(f"Different document model metadata for {name}")
    return files


def attach(directory, approved, dist):
    files = verify(directory, approved)
    for name in files:
        dest = dist / "Document" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / name, dest)
    verify(dist / "Document", approved)
    path = dist / "SokolBuild.json"
    receipt = assets.read(path)
    receipt.update(document_sha256=files, document_digest=approved)
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with (dist / "README.md").open("a", encoding="utf-8") as guide:
        guide.write("""
## Optional document lines

This copy includes a separately approved line detector. From this directory use

```sh
./sokol page.png --dense-lines "$PWD/Document/Detector.mlpackage" --json
```

Omit `--dense-lines` for standard screenshot OCR. Add `--document` when
combining this detector with `--angles`. The detector is unavailable with
`--incremental` and `--line`. See [model attribution](Document/Notices/NOTICE).
""")


def verify_reader(directory, approved):
    """Check a separately trained document recognizer, independent of the line detector."""
    files = inventory(directory)
    if assets.packs_digest(files) != approved:
        raise ValueError("Document reader files differ from the approved digest")
    exported = assets.read(directory / "coreml.json")
    if (
        not isinstance(exported, dict)
        or type(exported.get("step")) is not int
        or exported["step"] < 1
        or not isinstance(exported.get("checkpoint_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", exported["checkpoint_sha256"])
    ):
        raise ValueError("Invalid document reader checkpoint record")

    credits = assets.primary_credits(directory, exported)
    if not credits or not (directory / "licenses/NOTICE").read_bytes().strip():
        raise ValueError("Missing document reader training record or credits")
    payload = {"sokol.mlpackage/" + name for name in assets.PACK_FILES}
    if set(files) != payload | set(credits) | {"coreml.json"}:
        raise ValueError("Unexpected document reader files")
    if exported["files"] != {"models/" + name: files[name] for name in payload}:
        raise ValueError("Document reader weights differ from their export receipt")

    alphabet = assets.read(assets.ROOT / "training/alphabet.json")
    graph = (directory / "sokol.mlpackage" / assets.PACK_FILES[1]).read_bytes()
    if (
        len(alphabet) != 448
        or assets.coreml_metadata("sokol.step", str(exported["step"])) not in graph
        or assets.coreml_metadata("sokol.mode", "mask") not in graph
        or assets.coreml_metadata(
            "sokol.alphabet", json.dumps(alphabet, ensure_ascii=False)
        ) not in graph
        # Fixed two-strip FP16 logits [2, 256, 448] from the approved reader exporter.
        or b"\x0a\x05\x02\x80\x02\xc0\x03\x10\x90\x80\x04" not in graph
    ):
        raise ValueError("Incompatible document reader alphabet, step or packed shape")
    return files


def attach_reader(directory, approved, dist, has_detector, has_wide=False):
    files = verify_reader(directory, approved)
    for name in files:
        dest = dist / "DocumentReader" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / name, dest)
    verify_reader(dist / "DocumentReader", approved)
    path = dist / "SokolBuild.json"
    receipt = assets.read(path)
    export = assets.read(dist / "DocumentReader/coreml.json")
    receipt.update(
        document_reader_sha256=files,
        document_reader_digest=approved,
        document_reader_step=export["step"],
        document_reader_checkpoint_sha256=export["checkpoint_sha256"],
    )
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with (dist / "README.md").open("a", encoding="utf-8") as guide:
        packs = "SokolPacksWide" if has_wide else "SokolPacks"
        guide.write(f"""
## Optional document reader

For a scanned page, use the additional reader with the local specialist packs.

```sh
./sokol page.png --document --device coreml --model ./DocumentReader/sokol.mlpackage --world-packs ./{packs} --json
```

With a custom model, pass the specialist directory explicitly. The screenshot
and stream defaults stay unchanged. See [training credits](DocumentReader/licenses/NOTICE)
and [reader provenance](DocumentReader/training.json).
""")
        if has_wide:
            guide.write("""
This build selects the 8K CJK pack automatically for screenshots. The
document command selects the separate 16K pack. Both use the same executable.
""")
        if has_detector:
            guide.write("""
To also use the line detector, append `--dense-lines ./Document/Detector.mlpackage`
to that command.
""")
