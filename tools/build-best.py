#!/usr/bin/env python3
"""Build a standalone Mac reader. Write a new directory, print its path."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import macos_resources as assets
import mac_stream
import mac_document
import mac_primary
from interactive import materialize

ROOT = assets.ROOT
PACKS = ROOT / "models/SokolPacks-native24"
INDEX = ROOT / "models/training/packs-native24.json"
TRIPLES = {"arm64": "aarch64-apple-darwin", "x86_64": "x86_64-apple-darwin"}


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def run(*args):
    subprocess.run(args, check=True, stdout=sys.stderr)


def build_sources():
    paths = [
        ROOT / k
        for k in (
            "Cargo.lock",
            "Cargo.toml",
            "LICENSE",
            "THIRD_PARTY.md",
            "build.rs",
            ".cargo/config.toml",
            "tools/macos_resources.py",
            "tools/package-macos.sh",
            "tools/mac_stream.py",
            "tools/mac_document.py",
            "tools/mac_primary.py",
            "tools/build-best.py",
            "models/cpu.json",
            "models/coreml.json",
            "training/alphabet.json",
            "tools/world/prewarm.png",
            "tools/world/v4.json",
            "tools/interactive/materialize.py",
            "docs/quick-start.md",
        )
    ]
    for directory in ("src", "native", "third-party/core", "tools/mac_probes", "tools/interactive/graph",
                      "tools/interactive/rows"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file())
    files = {p.relative_to(ROOT).as_posix(): assets.sha(p) for p in paths}
    files.update(assets.model()["embedded_files_sha256"])
    return assets.packs_digest(files)


def hardware():
    if sys.platform != "darwin" or output("sysctl", "-in", "sysctl.proc_translated") == "1":
        raise ValueError("Run from a native macOS terminal, outside Rosetta")
    host = TRIPLES.get(platform.machine())
    if not host or f"host: {host}" not in output("rustc", "-vV").splitlines():
        raise ValueError("Use a native Rust toolchain for this Mac")
    docs = Path(output("rustc", "--print", "sysroot")) / "share/doc/rust"
    for file in ("COPYRIGHT-library.html", "licenses/Apache-2.0.txt", "licenses/MIT.txt"):
        if not (docs / file).is_file():
            raise ValueError(f"Missing Rust license notice: {docs / file}")
    return {
        "target": host,
        "model": output("sysctl", "-n", "hw.model"),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
        "cores": int(output("sysctl", "-n", "hw.physicalcpu")),
        "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
        "os_build": output("sw_vers", "-buildVersion"),
        "sdk": output("xcrun", "--sdk", "macosx", "--show-sdk-version"),
        "rustc": output("rustc", "-V"),
        "cargo": output("cargo", "-V"),
    }


def setup(machine, universal, packs, index):
    # Keep local code generation out of ordinary targets and universal releases.
    for key in list(os.environ):
        if (
            key
            in {
                "SOKOL_DEVICE",
                "SOKOL_LOCAL_CALIBRATION",
                "SOKOL_EXPECTED_MODEL_KEY",
                "SOKOL_BUILD_CALIBRATION",
                "RUSTFLAGS",
                "CARGO_ENCODED_RUSTFLAGS",
                "CARGO_BUILD_TARGET",
                "CARGO_BUILD_RUSTFLAGS",
            }
            or key.startswith(("CARGO_PROFILE_RELEASE_", "CFLAGS", "CXXFLAGS"))
            or key.startswith("CARGO_TARGET_")
            and key.endswith("_RUSTFLAGS")
        ):
            os.environ.pop(key)
    target = ROOT / "target/mac-cli" / ("universal" if universal else machine["model"])
    pin = output(sys.executable, "-I", "tools/macos_resources.py", "--verify-packs", packs, index)
    os.environ.update(
        CARGO_TARGET_DIR=str(target),
        SOKOL_PACKS_DIR=str(packs),
        SOKOL_EXPECTED_PACKS_DIGEST=pin,
    )
    os.environ.setdefault("CARGO_BUILD_JOBS", "2")
    if os.environ.get("CARGO_NET_OFFLINE") == "1":
        os.environ["CARGO_NET_OFFLINE"] = "true"
    floor = assets.cli_target()
    if int(output("sw_vers", "-productVersion").split(".")[0]) < int(floor.split(".")[0]):
        raise ValueError(f"This model needs macOS {floor} or later")
    for triple in TRIPLES.values() if universal else (machine["target"],):
        libs = Path(output("rustc", "--target", triple, "--print", "target-libdir"))
        if not libs.is_dir():
            raise ValueError(f"Missing Rust target. Run rustup target add {triple}")
        subprocess.run(
            ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", triple],
            stdout=subprocess.DEVNULL,
            check=True,
        )
    return target, floor


def launcher(dist, machine, policy):
    # Only fixed arguments. Preserve the caller's working directory for image paths.
    args = mac_stream.profile_args(policy)
    command = " ".join(
        '"$dir/' + arg + '"' if arg in ("SokolPacks", mac_stream.GRAPH, mac_stream.ROWS_GRAPH)
        else shlex.quote(arg)
        for arg in args
    )
    tool = dist / "sokol-stream"
    tool.write_text(
        f"""#!/bin/sh
set -eu
[ "$#" -eq 0 ] || {{ echo 'Pass JSON lines on stdin. For other modes use sokol.' >&2; exit 2; }}
dir=$(CDPATH='' cd -- "$(/usr/bin/dirname "$0")" && pwd -P)
if [ "$(/usr/sbin/sysctl -n hw.model)" != {shlex.quote(machine["model"])} ] ||
   [ "$(/usr/bin/sw_vers -buildVersion)" != {shlex.quote(machine["os_build"])} ]; then
    echo 'Mac or OS changed. Rerun tools/build-best.py on this Mac.' >&2
    exit 1
fi
unset SOKOL_DEVICE
exec "$dir/sokol" {command}
""",
        encoding="utf-8",
    )
    tool.chmod(0o755)


def local(dist, work, machine, target, floor, sme_router, fast_rows):
    host = machine["target"]
    flag = "-mcpu=native" if host.startswith("aarch64") else "-march=native"
    flags = ["-Ctarget-cpu=native", f"--remap-path-prefix={Path.home()}=/build"]
    os.environ.update(
        CARGO_PROFILE_RELEASE_OPT_LEVEL="3",
        CARGO_PROFILE_RELEASE_LTO="fat",
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
        MACOSX_DEPLOYMENT_TARGET=floor,
    )
    for name in ("CFLAGS", "CXXFLAGS"):
        os.environ[f"{name}_{host.replace('-', '_')}"] = flag
    model_id = output(sys.executable, "-I", "tools/macos_resources.py", "--model-id")
    features = ["--features=sme-router"] if sme_router and host.startswith("aarch64") else []
    run("cargo", "build", "--release", "--locked", "--bin", "sokol", "--target", host, *features)
    cli = dist / "sokol"
    shutil.copy(target / host / "release/sokol", cli)
    run(
        "codesign",
        "--force",
        "--options",
        "runtime",
        "--timestamp=none",
        "--identifier",
        "org.sokolocr.sokol",
        "--sign",
        os.environ.get("SOKOL_SIGN_IDENTITY") or "-",
        cli,
    )
    run("codesign", "--verify", "--strict", cli)
    if output("xcrun", "lipo", "-archs", cli) != platform.machine():
        raise ValueError("Unexpected binary architecture")
    run(
        sys.executable,
        "-I",
        "tools/macos_resources.py",
        "--expected-model",
        model_id,
        *(["--sme-slice", cli] if sme_router else []),
        "sokol-ocr",
        dist,
        host,
    )
    shutil.copyfile(ROOT / "docs/quick-start.md", dist / "README.md")
    if fast_rows:
        attach_rows(dist)
    profile = mac_stream.tune(dist, work, fast_rows and host.startswith("aarch64"))
    graph = dist / mac_stream.GRAPH
    if not profile["selected"].startswith("interactive-") and graph.exists():
        shutil.rmtree(graph)
    launcher(dist, machine, profile["selected"])
    profile.update(
        schema=1,
        machine=machine,
        executable_sha256=assets.sha(cli),
        minimum_macos=floor,
        compile={"rust": flags[0], "clang": flag, "lto": "fat", "opt_level": 3},
    )
    print(f"Stream choice: {profile['selected']}", file=sys.stderr)
    return profile


def check_rows():
    if (
        not hasattr(materialize, "ROWS_FILES")
        or "sokol_coreml_row_widths" not in (ROOT / "native/coreml.h").read_text()
        or "sokol_coreml_row_widths" not in (ROOT / "src/coreml.rs").read_text()
    ):
        raise ValueError("This checkout lacks the four-width Core ML reader")
    identity = assets.model()
    if (
        identity["step"] != 311500
        or identity["checkpoint_sha256"] != "1d368ac4dfa94a818076ecaa19f25ca6d43f157f14a08d2010d868c287496771"
        or assets.sha(materialize.DEFAULT_WEIGHTS) != materialize.ROWS_FILES[materialize.WEIGHTS]
    ):
        raise ValueError("--fast-rows requires the original step 311500 primary weights")


def attach_rows(dist):
    graph = dist / "FastRows.mlpackage"
    materialize.materialize(graph, materialize.DEFAULT_WEIGHTS, rows=True)
    files = mac_document.inventory(graph)
    if files != {k.as_posix(): v for k, v in materialize.ROWS_FILES.items()}:
        raise ValueError("Unexpected four-width graph contents")
    path = dist / "SokolBuild.json"
    receipt = assets.read(path)
    receipt.update(fast_rows_sha256=files, fast_rows_digest=assets.packs_digest(files),
                   fast_rows_step=311500, fast_rows_widths=[256, 512, 1024, 2048])
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with (dist / "README.md").open("a", encoding="utf-8") as guide:
        guide.write("""
## Optional four-width graph

For repeated requests on Apple silicon, try the step 311500 primary with
widths 256, 512, 1024 and 2048. From this directory use

```sh
./sokol image.png --device coreml --model ./FastRows.mlpackage --world-packs ./SokolPacks --json
```

For a long-lived reader, replace `image.png` with `--stream`. Each new width
can cost extra time and memory on first use. Check your workload before
selecting this graph. The default CLI continues to use the embedded model.
""")


def optional_profiles(args, work, dist):
    # Add model files and extend the receipt without altering the signed CLI.
    if args.universal:
        archive = dist / "Sokol-OCR-macOS-world.zip"
        run("ditto", "-x", "-k", archive, work)
        dist = work / "Sokol-OCR-world"
    cli = dist / "sokol"
    run("codesign", "--verify", "--strict", "--all-architectures", cli)
    flags = output(cli, "--help")
    if args.document_dir:
        if "--dense-lines" not in flags:
            raise ValueError("This CLI source lacks --dense-lines support")
        mac_document.attach(args.document_dir, args.document_sha256, dist)
    if args.wide_dir:
        attach_wide(args.wide_dir, args.wide_digest, dist)
    if args.document_reader_dir:
        if not {"--model", "--world-packs", "--document"}.issubset(flags.split()):
            raise ValueError("This CLI source lacks optional document reader support")
        mac_document.attach_reader(
            args.document_reader_dir, args.document_reader_sha256, dist,
            has_detector=args.document_dir is not None,
            has_wide=args.wide_dir is not None,
        )
    if args.universal and args.fast_rows:
        attach_rows(dist)
    if args.page_packs:
        page_marker(args.page_packs, dist, flags)
    if args.universal:
        updated = work / "profiles.zip"
        run("ditto", "-c", "-k", "--norsrc", "--noextattr", "--noacl", "--keepParent", dist, updated)
        updated.replace(archive)


def page_marker(packs, dist, flags):
    # Check option definitions, not examples in the signed executable's help.
    options = set(re.findall(r"(?m)^[ \t]+(?:-\w,[ \t]+)?(--[a-z0-9-]+)(?=\s|$)", flags))
    missing = {"--page", "--crop", "--fast-rows", "--stream", "--incremental", "--warm", "--json"} - options
    if missing:
        raise ValueError("Signed CLI lacks V4 options: " + ", ".join(sorted(missing)))
    path = dist / "SokolBuild.json"
    receipt = assets.read(path)
    receipt["page_packs"] = packs
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with (dist / "README.md").open("a", encoding="utf-8") as guide:
        guide.write("""
## V4 shortcuts

Use `./sokol scan.png --page --json` for full document processing with the wide
CJK reader. For tightly cropped labels or a few lines, the experimental
`./sokol label.png --crop --json` also handles short rows. It may suppress
low-confidence text. Use `./sokol frame.png --fast-rows --json` for the four-width primary.
For repeated images try `./sokol --fast-rows --stream --incremental --warm`.
The first request includes the cost of warming the models.
""")


def wide_pack(root, directory, pins):
    # A checkout stores only the differences from the 8K reader. An
    # extracted dual edition already carries a complete 16K pack.
    wide = root / "SokolPacksWide"
    checkout = ROOT / "models/v4"
    if root == checkout.resolve() or (not wide.exists() and not wide.is_symlink()):
        overlay = checkout / "Wide"
        if not overlay.is_dir():
            raise ValueError("Missing wide V4 reader. Restore models/v4/Wide or supply "
                             "an extracted --v4-dir release with SokolPacksWide.")
        changed = mac_document.inventory(overlay)
        if assets.packs_digest(changed) != pins["wide_overlay_digest"]:
            raise ValueError("V4 wide assets differ from their approved digest")
        wide = directory.resolve() / "SokolPacksWide"
        assets.copy_packs(root / "SokolPacks", wide)
        for name in changed:
            dest = wide / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(overlay / name, dest)
    digest = assets.packs_digest(mac_document.inventory(wide))
    if digest != pins["packs"]["hanPlusCJK-374000"]:
        raise ValueError("Reconstructed V4 wide reader differs from the approved release")
    return wide


def attach_wide(source, expected, dist):
    files = assets.copy_packs(source, dist / "SokolPacksWide")
    if assets.packs_digest(files) != expected:
        raise ValueError("V4 wide reader changed while copying")
    path = dist / "SokolBuild.json"
    receipt = assets.read(path)
    receipt.update(wide_packs_sha256=files, wide_packs_digest=expected)
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def v4(args, directory):
    # Trust the checkout, never a build receipt or executable from the input.
    pins = assets.read(ROOT / "tools/world/v4.json")
    if assets.model()["checkpoint_sha256"] != pins["primary_checkpoint_sha256"]:
        raise ValueError("This checkout does not contain the V4 primary checkpoint")
    root = args.v4_root.resolve(strict=True)
    packs = root / "SokolPacks"
    files = mac_document.inventory(packs)
    digest = assets.packs_digest(files)
    if digest == pins["packs"]["hanPlusCJK-374000"]:
        args.page_packs = "SokolPacks"
    elif digest == pins["packs"]["printCJK-351800"]:
        wide = wide_pack(root, directory, pins)
        if args.v4_wide:
            packs = wide
            files = mac_document.inventory(packs)
            digest = pins["packs"]["hanPlusCJK-374000"]
            args.page_packs = "SokolPacks"
        else:
            args.wide_dir = wide
            args.wide_digest = pins["packs"]["hanPlusCJK-374000"]
            args.page_packs = "SokolPacksWide"
    else:
        raise ValueError("Unrecognized V4 specialist pack. Check the release and directory.")
    args.packs_dir = packs
    args.packs_index = directory / "packs.json"
    args.packs_index.write_text(json.dumps({"files": files, "sha256": digest}), encoding="utf-8")
    args.document_dir = root / "Document"
    args.document_sha256 = pins["document_digest"]
    args.document_reader_dir = root / "DocumentReader"
    args.document_reader_sha256 = pins["document_reader_digest"]
    args.sme_router = True
    args.fast_rows = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination", type=Path, nargs="?", help="new directory, default: timestamp under build/"
    )
    parser.add_argument("--universal", action="store_true", help="portable ZIP without host tuning")
    parser.add_argument("--prewarm", action="store_true",
                        help="prepare the native screen readers in this account's Core ML cache after building")
    parser.add_argument("--sme-router", action="store_true", help="enable runtime-gated SME2 routing on arm64")
    parser.add_argument("--fast-rows", action="store_true", help="also ship the optional four-width graph")
    parser.add_argument("--base-dir", type=Path, help="paired CPU and Core ML primary export")
    parser.add_argument("--base-sha256", help="trusted SHA-256 of the .pt checkpoint used for both exports")
    parser.add_argument("--packs-dir", type=Path, help="alternative specialist pack directory")
    parser.add_argument("--packs-index", type=Path, help="trusted file list and digest for --packs-dir")
    parser.add_argument("--document-dir", type=Path, help="approved detector and attribution folder")
    parser.add_argument("--document-sha256", help="trusted digest supplied by the detector maintainer")
    parser.add_argument("--document-reader-dir", type=Path, help="approved optional Core ML reader folder")
    parser.add_argument("--document-reader-sha256", help="trusted digest for the complete reader folder")
    edition = parser.add_mutually_exclusive_group()
    edition.add_argument("--v4", dest="v4_root", action="store_const", const=ROOT / "models/v4",
                         help="use the complete V4 profile in this checkout")
    edition.add_argument("--v4-dir", dest="v4_root", type=Path, metavar="DIR",
                         help="read the V4 model folders from an extracted release")
    edition.add_argument("--v4-wide", action="store_true",
                         help="use only the wide V4 pack as the default")
    parser.set_defaults(wide_dir=None, page_packs=None)
    args = parser.parse_args()
    if args.prewarm and args.universal:
        parser.error("Run ./sokol-prewarm on the target Mac after extracting the universal archive")
    if args.v4_wide:
        args.v4_root = ROOT / "models/v4"
    if args.v4_root is None:
        return build(parser, args)
    if any(v is not None for v in (
        args.base_dir, args.base_sha256, args.packs_dir, args.packs_index, args.document_dir,
        args.document_sha256, args.document_reader_dir, args.document_reader_sha256,
    )):
        parser.error("A V4 profile cannot be combined with individual model overrides")
    with tempfile.TemporaryDirectory(prefix="sokol-v4-") as work:
        v4(args, Path(work))
        return build(parser, args)


def build(parser, args):
    if (args.base_dir is None) != (args.base_sha256 is None):
        parser.error("Provide both --base-dir and --base-sha256")
    if args.base_dir:
        args.base_dir = args.base_dir.resolve(strict=True)
    if bool(args.packs_dir) != bool(args.packs_index):
        parser.error("Provide both --packs-dir and --packs-index")
    packs = (args.packs_dir or PACKS).resolve(strict=True)
    index = (args.packs_index or INDEX).resolve(strict=True)
    if args.document_dir is not None or args.document_sha256 is not None:
        if not (args.document_dir and args.document_sha256):
            parser.error("Provide both --document-dir and --document-sha256")
        args.document_dir = args.document_dir.absolute()
        mac_document.verify(args.document_dir, args.document_sha256)
    if args.document_reader_dir is not None or args.document_reader_sha256 is not None:
        if not (args.document_reader_dir and args.document_reader_sha256):
            parser.error("Provide both --document-reader-dir and --document-reader-sha256")
        args.document_reader_dir = args.document_reader_dir.absolute()
        mac_document.verify_reader(args.document_reader_dir, args.document_reader_sha256)
    flavor = "universal" if args.universal else "native"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    dest = (args.destination or ROOT / "build" / f"mac-{flavor}-{stamp}").absolute()
    os.chdir(ROOT)
    if dest.exists() or dest.is_symlink():
        parser.error(f"Choose a new directory, {dest} already exists")
    if args.base_dir:
        # The child has a normal source layout with both primary exports already
        # in place. No model environment variable or runtime override survives.
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".sokol-base-") as path:
            snapshot = Path(path).resolve() / "source"
            mac_primary.stage(snapshot, args.base_dir, args.base_sha256)
            command = [sys.executable, "-I", snapshot / "tools/build-best.py", dest,
                       "--packs-dir", packs, "--packs-index", index]
            if args.universal:
                command.append("--universal")
            if args.prewarm:
                command.append("--prewarm")
            if args.sme_router:
                command.append("--sme-router")
            if args.fast_rows:
                command.append("--fast-rows")
            if args.document_dir:
                command.extend(["--document-dir", args.document_dir,
                                "--document-sha256", args.document_sha256])
            if args.document_reader_dir:
                command.extend(["--document-reader-dir", args.document_reader_dir,
                                "--document-reader-sha256", args.document_reader_sha256])
            subprocess.run(command, check=True, cwd=snapshot)
        return
    if args.fast_rows:
        check_rows()
    machine = hardware()
    sources = build_sources()
    # Restoring a checkout after a newer overlay can leave all its source
    # timestamps older than the shared Cargo cache. Bind this build by content.
    os.environ["SOKOL_BUILD_INPUTS"] = sources
    target, floor = setup(machine, args.universal, packs, index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".sokol-build-") as path:
        work = Path(path).resolve()
        dist = work / "output"
        dist.mkdir()
        if args.universal:
            # The archive may still get additional model files. Publish a digest only after that.
            subprocess.run(
                ["tools/package-macos.sh", "cli", dist, *(["--sme-router"] if args.sme_router else [])],
                check=True, stdout=sys.stderr, env={**os.environ, "SOKOL_STAGING": "1"},
            )
        else:
            profile = local(dist, work, machine, target, floor, args.sme_router, args.fast_rows)
        if args.document_dir or args.document_reader_dir or (args.universal and args.fast_rows):
            optional_profiles(args, work, dist)
        if sources != build_sources():
            raise ValueError("Source changed during the build. Rerun after edits finish.")
        if not args.universal:
            profile["source_sha256"] = sources
            profile["build_receipt_sha256"] = assets.sha(dist / "SokolBuild.json")
            (dist / "MacProfile.json").write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
        paths = sorted(p for p in dist.rglob("*") if p.is_file())
        (dist / "SHA256SUMS").write_text(
            "".join(f"{assets.sha(p)}  {p.relative_to(dist)}\n" for p in paths)
        )
        if args.universal:
            print((dist / "SHA256SUMS").read_text().rstrip(), file=sys.stderr)
        dist.rename(dest)
    if args.prewarm:
        # Core ML can specialize for an executable's location. Run only
        # after publishing the directory, under the caller's normal home.
        run(dest / "sokol-prewarm")
    print(dest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, RuntimeError, ValueError, subprocess.SubprocessError) as err:
        sys.exit(f"Mac build stopped: {err}")
