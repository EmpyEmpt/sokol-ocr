"""Build the native Windows CLI ZIP with its embedded CPU reader and notices."""

import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ARCHES = {"x86_64-pc-windows-msvc": "x64", "aarch64-pc-windows-msvc": "arm64"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    args.out = args.out.resolve()
    os.chdir(ROOT)
    host = subprocess.check_output(["rustc", "-vV"], text=True)
    target = next(line.split()[1] for line in host.splitlines() if line.startswith("host:"))
    if target not in ARCHES:
        parser.error("Use a Windows x64 or ARM64 MSVC Rust toolchain")

    # The notice collector reads Cargo's plain-text dependency tree.
    os.environ["CARGO_TERM_COLOR"] = "never"
    # Panic locations can retain the packager's home and checkout paths.
    flags = os.environ.get("CARGO_ENCODED_RUSTFLAGS")
    if flags is None:
        flags = "\x1f".join(os.environ.get("RUSTFLAGS", "").split())
    paths = (Path.home(), Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")), ROOT)
    mappings = [f"--remap-path-prefix={src}={dest}" for src, dest in zip(paths, ("build", "cargo", "sokol-ocr"))]
    os.environ["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(filter(None, [flags, *mappings]))
    tools = runpy.run_path(str(ROOT / "tools/macos_resources.py"))
    sha = tools["sha"]
    weights = ROOT / "models/cpu.json"
    model = tools["read"](weights)
    lock = sha(ROOT / "Cargo.lock")
    build = subprocess.check_output([
        "cargo", "build", "--release", "--locked", "--bin", "sokol", "--target", target,
        "--message-format=json-render-diagnostics",
    ])
    binary, = (Path(artifact["executable"]) for artifact in map(json.loads, build.splitlines())
               if artifact.get("executable") and artifact["target"]["name"] == "sokol")
    if (model != tools["read"](weights) or lock != sha(ROOT / "Cargo.lock")
            or sha(ROOT / "models/sokol.bin") != model["files"]["models/sokol.bin"]):
        raise ValueError("Build inputs changed during compilation")

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f"Sokol-OCR-Windows-{ARCHES[target]}.zip"
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp) / "Sokol-OCR"
        stage.mkdir()
        shutil.copyfile(binary, stage / "sokol.exe")
        shutil.copyfile(ROOT / "docs/windows.md", stage / "README.md")
        notices = stage / "Notices"
        tools["notices"](notices, [target], runtime_only=False)
        training = ROOT / "models/PrimaryTraining"
        for name in tools["primary_credits"](training, model):
            dest = notices / "Primary" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(training / name, dest)
        receipt = dict(model, product="sokol-ocr", targets=[target], device="cpu",
                       cargo_lock_sha256=lock, executable_sha256=sha(stage / "sokol.exe"))
        receipt["notices_sha256"] = {
            path.relative_to(stage).as_posix(): sha(path)
            for path in sorted(notices.rglob("*")) if path.is_file()
        }
        (stage / "SokolBuild.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
        package = shutil.make_archive(str(stage), "zip", temp, stage.name)
        os.replace(package, archive)
    print(f"{sha(archive)}  {archive}")


if __name__ == "__main__":
    main()
