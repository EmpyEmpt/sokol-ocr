#!/usr/bin/env python3
"""Stage Sokol runtime assets before signing. No GUI or network access."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LICENSE_NAME = re.compile(
    r"^(?:LICENSE|LICENCE|COPYING|NOTICE|PATENTS|COPYRIGHT|OFL|UFL)(?:[-._].*)?$",
    re.IGNORECASE,
)
PACK_FILES = (
    "Manifest.json",
    "Data/com.apple.CoreML/model.mlmodel",
    "Data/com.apple.CoreML/weights/weight.bin",
)
LANGUAGE_CREDITS = ("LICENSE.chromium", "LICENSE.android", "LICENSE.unicode",
                    "NOTICE.challenger", "inputs-challenger.json")
LANGUAGE_CONTEXT = "models/language/context.bin"
FIELD_MODEL = "src/layout/field_model.rs"
HAN16_ALPHABET = "training/han16/alphabet.json"
HAN16_SHA256 = "ecec2c5f02ead80e6773760ff63f2845c95eb9a8aed113d40d7641f2acb1f4ea"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def cli_target():
    # The converter emits this exact protobuf map entry for FP16 masked graphs.
    # Their FP16 input/output format requires macOS 13. The original FP32
    # interface remains available on macOS 12 without importing coremltools.
    models = [ROOT / "models/sokol.mlpackage"]
    packs = os.getenv("SOKOL_PACKS_DIR")
    if packs:
        models.extend(Path(packs) / f"sokol-{tag}.mlpackage" for tag in ("cjk", "indic", "rtl"))
    for package in models:
        path = package / PACK_FILES[1]
        if path.is_file():
            program = path.read_bytes()
            if (b"\x0a\x0asokol.mode\x12\x04mask" in program
                    or b"\x0a\x0asokol.mode\x12\x0dmask-rowslice" in program):
                return "13.0"
    return "12.0"


def lineage(recipe):
    """Immediate parent identities can describe a later run or blend."""
    parents = recipe.get("parents", [])
    if not isinstance(parents, list):
        raise ValueError("Expected a list of immediate parent checkpoints")
    for parent in parents:
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+", parent["branch"])
                or not re.fullmatch("[0-9a-f]{64}", parent["checkpoint_sha256"])
                or type(parent["step"]) is not int or parent["step"] < 1):
            raise ValueError("Expected a branch, step and SHA-256 for each parent")
    if len(parents) > 1 or any("weight" in row for row in parents):
        weights = [row.get("weight") for row in parents]
        if (any(type(w) not in (int, float) or not 0 < w <= 1 for w in weights)
                or not math.isclose(sum(weights), 1.0, abs_tol=1e-6)):
            raise ValueError("Provide positive blend weights summing to one")


def primary_credits(directory, identity):
    # The optional metadata is public. Read no unlisted training files or run logs.
    index = directory / "training.json"
    licenses = directory / "licenses"
    if not any(p.exists() or p.is_symlink() for p in (index, licenses)):
        return {}
    if (not index.is_file() or index.is_symlink() or licenses.is_symlink()
            or not licenses.is_dir()):
        raise ValueError("Provide both training.json and a flat licenses/ directory")
    record = read(index)
    expected = record["licenses_sha256"]
    if (not isinstance(expected, dict) or type(record["step"]) is not int
            or any(record[k] != identity[k] for k in ("checkpoint_sha256", "step"))
            or not isinstance(record["training"], dict) or not record["training"]
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", record["branch"])
            or "NOTICE" not in expected or set(expected) != {p.name for p in licenses.iterdir()}):
        raise ValueError("Incomplete primary training record or mismatched checkpoint")
    lineage(record)
    files = extra_notices({"primary": {"additional_notices": expected}}, [])
    for name, digest in files.items():
        path = directory / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size == 0 or sha(path) != digest:
            raise ValueError(f"Different or missing primary training notice: {name}")
    return {"training.json": sha(index), **files}


def coreml_metadata(key, value):
    # Length-delimited protobuf fields emitted by training/convert_coreml.py.
    raw = value.encode()
    size = len(raw)
    length = bytearray()
    while size >= 128:
        length.append(128 | (size & 127))
        size >>= 7
    length.append(size)
    return bytes([10, len(key)]) + key.encode() + b"\x12" + length + raw


def extended_credits():
    # Keep these beside the graph and vocabulary in every wide specialist pack.
    inputs = ROOT / "training/han16"
    return {
        "NOTICE-han16": (inputs / "NOTICE", "5fbf956a882d50c1f3cdd1809fa60eefd41db494fccbe97b890f6a7b84ea1f3a"),
        "han16-receipt.json": (inputs / "receipt.json", "9ec824312f6bd1495f41380b308bef5d7f35b236b6a0fdd891e09a5cefd7b8ad"),
        "han16-alphabet-receipt.json": (inputs / "alphabet-receipt.json", "46e951cf93cb2cfa8a22654172663e1b9020da0d704c7935a93cde3e892c4629"),
    }


def cjk_dictionary(package):
    # The converter emits a fixed output field [1,256,C] with Float16 values.
    # Choose the matching dictionary by shape, even if a directory is renamed.
    graph = (package / PACK_FILES[1]).read_bytes()
    base = ROOT / "training/cjk/alphabet.json"
    extended = ROOT / HAN16_ALPHABET
    if b"\x0a\x06\x01\x80\x02\x80\x80\x01\x10\x90\x80\x04" not in graph[:1024]:
        return base
    if sha(extended) != HAN16_SHA256:
        raise ValueError("Unrecognized extended CJK vocabulary")
    alphabet = read(extended)
    if (alphabet[:8192] != read(base) or len(alphabet) != 16384
            or coreml_metadata("sokol.mode", "mask") not in graph
            or coreml_metadata("sokol.alphabet", json.dumps(alphabet, ensure_ascii=False)) not in graph):
        raise ValueError("Extended CJK metadata and exported vocabulary disagree")
    return extended


def model():
    cpu = read(ROOT / "models/cpu.json")
    ml = read(ROOT / "models/coreml.json")
    alphabet_file = ROOT / "training/alphabet.json"
    alphabet = read(alphabet_file)
    with (ROOT / "models/sokol.bin").open("rb") as source:
        header = source.read(32)
    if (len(alphabet) != int.from_bytes(header[16:20], "little")
            or cpu["step"] != int.from_bytes(header[20:24], "little")
            or any(cpu[k] != ml[k] for k in ("checkpoint_sha256", "step"))):
        raise ValueError("Inconsistent model exports or alphabet")
    extras = ("models/language/profiles.bin", "models/router.f32", "models/upright.f32",
              "models/probe.u8", "tools/scene/alphabet.json",
              "training/indic/alphabet.json", "training/rtl/alphabet.json", "models/context/nasal.f32")
    if "/cjk.rs" in (ROOT / "src/indic.rs").read_text():
        extras += ("training/cjk/alphabet.json", HAN16_ALPHABET)
    if (ROOT / LANGUAGE_CONTEXT).is_file():
        extras += (LANGUAGE_CONTEXT,)
    if (ROOT / FIELD_MODEL).is_file():
        extras += (FIELD_MODEL,)
    # Include the bytes actually compiled into the CLI, including new script
    # router and notation tables. Generated OUT_DIR data is covered by its
    # source alphabets above and by the primary alphabet in the build digest.
    embedded = {name: sha(ROOT / name) for name in extras}
    for path in (ROOT / "src").rglob("*.rs"):
        for relative in re.findall(r'include_(?:bytes|str)!\s*\(\s*"([^"]+)"', path.read_text()):
            source = Path(os.path.normpath(path.parent / relative))
            name = source.relative_to(ROOT).as_posix()
            if name not in embedded:
                embedded[name] = sha(source)
    for name, digest in {**cpu["files"], **ml["files"]}.items():
        if embedded.get(name) != digest:
            raise ValueError(f"Different or unreferenced primary export: {name}")
    return {
        "step": cpu["step"],
        "checkpoint_sha256": cpu["checkpoint_sha256"],
        "alphabet_classes": len(alphabet),
        "alphabet_sha256": sha(alphabet_file),
        "embedded_files_sha256": embedded,
    }


def check_split(directory):
    """A split CJK classifier belongs to one exact trunk and dictionary."""
    data = (directory / "sokol-cjk.bin").read_bytes()
    if len(data) != 2639824 or data[:8] != b"SKJ160A1":
        raise ValueError("Unexpected CJK classifier format")
    basis = hashlib.sha256((directory / "sokol-cjk.json").read_bytes())
    for path in PACK_FILES[1:]:
        basis.update((directory / "sokol-cjk.mlpackage" / path).read_bytes())
    if data[8:40] != basis.digest() or data[40:72] != hashlib.sha256(data[72:]).digest():
        raise ValueError("CJK classifier does not match the shipped model")
    decoder = ROOT / "src/shortlist.rs"
    if (not decoder.is_file() or "SKJ160A1" not in decoder.read_text()
            or "shortlist::Classifier::open" not in (ROOT / "src/indic.rs").read_text()
            or "native/shortlist.cpp" not in (ROOT / "build.rs").read_text()):
        raise ValueError("This checkout does not support the split CJK classifier")


def verify_native(directory, sources, digests):
    for tag in ("indic", "rtl", "cjk"):
        entry = sources[tag]
        training = ROOT / "training" / tag
        receipt = training / "receipt.json"
        if entry["training_data_receipt_sha256"] != sha(receipt):
            raise ValueError(f"Different training receipt for {tag}")
        if "extra_training_data_receipt_sha256" in entry:
            if entry["extra_training_data_receipt_sha256"] != sha(training / "mono-receipt.json"):
                raise ValueError(f"Different monospaced training receipt for {tag}")
        for license_name, digest in read(receipt)["licenses_sha256"].items():
            path = f"licenses/NOTICE-{tag}" if license_name == "NOTICE" else "licenses/" + license_name
            if digests.get(path) != digest:
                raise ValueError(f"Different training notice: {path}")
        files = {path: h for path, h in digests.items() if path.startswith(f"sokol-{tag}.")}
        if files != entry["files"]:
            raise ValueError(f"Reader files differ from sources.json for {tag}")
    if "sokol-cjk.bin" in digests:
        manifest = ROOT / "models/training/classifier.json"
        cjk = sources["cjk"]
        if sha(manifest) != cjk["classifier_receipt_sha256"]:
            raise ValueError("Missing or different CJK classifier receipt")
        trained = read(manifest)
        if any(cjk[key] != trained[key] for key in ("step", "checkpoint_sha256", "files")):
            raise ValueError("Classifier and CJK export metadata disagree")
        check_split(directory)


def packs_digest(files):
    # Match the release scorer's directory identity, independent of the installation path.
    index = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(index.encode()).hexdigest()


def extra_notices(sources, reserved):
    # Explicit, flat, content-addressed credits only. Case-insensitive Mac
    # filesystems would otherwise allow a new entry to overwrite a base notice.
    used = {name.casefold() for name in reserved}
    extras = {}
    for entry in sources.values():
        for name, digest in entry.get("additional_notices", {}).items():
            path = "licenses/" + name
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", name)
                    or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                    or (path.casefold() in used and extras.get(path) != digest)):
                raise ValueError(f"Invalid or conflicting reader notice: {name}")
            used.add(path.casefold())
            extras[path] = digest
    return extras


def copy_packs(source, dest=None):
    # Stage only the exact published package layout. Do not copy caches,
    # hidden files or any other local model experiments beside these inputs.
    expected = ROOT / "tools/world"
    upstream = read(expected / "sources.json")
    sources = read(source / "sources.json")
    # Either the original dedicated readers or a promoted joint reader must
    # cover each script. Latin-mobile is optional for manually selected runs.
    native = {"indic": {"hi", "bn", "th"}, "rtl": {"ar", "he"}, "cjk": {"zh-ja", "ko"}}
    required = set()
    notices = ["sources.json", "NOTICE"]
    if "cjk" in sources:
        if sources.keys() != native.keys() or "/cjk.rs" not in (ROOT / "src/indic.rs").read_text():
            raise ValueError("Native CJK requires a matching decoder and the Indic + RTL readers")
        if (source / "sokol-cjk.bin").exists():
            notices.append("sokol-cjk.bin")
    else:
        notices.append("LICENSE-APACHE-2.0")
        if sha(source / "LICENSE-APACHE-2.0") != sha(expected / "LICENSE-APACHE-2.0"):
            raise ValueError("Missing or modified reader license")
    for tag, replaces in native.items():
        if tag in sources:
            name = "sokol-" + tag
            if sources[tag]["name"] != name:
                raise ValueError(f"Incorrect native reader name for {tag}")
            alphabet = read(source / f"{name}.json")
            vocabulary = (cjk_dictionary(source / f"{name}.mlpackage") if tag == "cjk"
                          else ROOT / "training" / tag / "alphabet.json")
            if vocabulary == ROOT / HAN16_ALPHABET:
                declared = sources[tag].get("additional_notices", {})
                if any(declared.get(credit) != digest for credit, (_, digest) in extended_credits().items()):
                    raise ValueError("Missing or different extended CJK credits")
            if alphabet != read(vocabulary):
                raise ValueError(f"Reader vocabulary differs from the compiled decoder for {name}")
            notices.extend([f"{name}.json", f"licenses/NOTICE-{tag}"])
        else:
            required.update(replaces)
    if not required.issubset(sources):
        raise ValueError(f"Missing reader sources: {sorted(required.difference(sources))}")
    for tag in sources.keys() - native.keys():
        if tag not in upstream or sources[tag] != upstream[tag]:
            raise ValueError(f"Unknown or changed reader source: {tag}")
    if native.keys() & sources.keys():
        notices.extend("licenses/" + f for f in ("APACHE-2.0", "CC0-1.0", "CHROMIUM_LICENSE", "UNICODE_LICENSE"))
    extras = extra_notices(sources, notices)
    notices.extend(extras)
    names = [entry["name"] for entry in sources.values()]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names):
        raise ValueError("Unexpected reader names in sources.json")
    digests = {}
    files = [f"{name}.mlpackage/{f}" for name in names for f in PACK_FILES]
    for name in notices + files:
        src = source / name
        if not src.is_file() or src.stat().st_size == 0 or src.resolve() != src:
            raise ValueError(f"Missing, empty or linked reader asset: {name}")
        if dest is not None:
            dst = dest / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            src = dst
        digests[name] = sha(src)
        if name in extras and digests[name] != extras[name]:
            raise ValueError(f"Different reader notice: {name}")
    if "cjk" in sources:
        verify_native(dest or source, sources, digests)
    return digests


def cargo_packages(root, package, targets):
    """Normal dependencies only, for the selected binary's actual target(s)."""
    result = {}
    for target in targets:
        def cargo(command, *args):
            return subprocess.check_output(
                ["cargo", command, "--locked", "--offline", *args], cwd=root, text=True
            )

        tree = cargo("tree", "-p", package, "--edges", "normal,no-proc-macro",
                     "--target", target, "--prefix", "none", "--format", "{p}")
        used = {tuple(line.split()[:2]) for line in tree.splitlines() if line}
        metadata = json.loads(cargo("metadata", "--format-version", "1",
                                    "--filter-platform", target))
        for dep in metadata["packages"]:
            key = dep["name"], "v" + dep["version"]
            if key in used:
                result[key] = dep
        if used.difference(result):
            raise ValueError(f"Missing Cargo metadata: {sorted(used.difference(result))}")
    if not any(name == "sokol-ocr" for name, _ in result):
        raise ValueError("The selected build does not include Sokol")
    return result


def notices(output, targets, runtime_only):
    output.mkdir()
    for name in ("LICENSE", "THIRD_PARTY.md"):
        shutil.copyfile(ROOT / name, output / name)
    shutil.copytree(ROOT / "third-party/core", output / "third-party/core")

    # The binary carries both alphabets even when shipped with a narrow pack.
    # Preserve the upstream paths referenced by the shared vocabulary notice.
    alphabet = output / "Han16"
    (alphabet / "supplement").mkdir(parents=True)
    shutil.copyfile(ROOT / "training/han16/NOTICE", alphabet / "NOTICE")
    for name in ("NOTICE-cjk", "APACHE-2.0", "CC0-1.0", "CHROMIUM_LICENSE", "UNICODE_LICENSE"):
        shutil.copyfile(ROOT / "models/SokolPacks-native24/licenses" / name, alphabet / name)
    for name in ("NOTICE", "sources.json", "CC0-1.0", "MIT-Microsoft"):
        shutil.copyfile(ROOT / "training/supplement" / name, alphabet / "supplement" / name)
    lang = ROOT / "models/language"
    has_challenger = any((lang / name).exists() for name in LANGUAGE_CREDITS[1:])
    credits = LANGUAGE_CREDITS if has_challenger else LANGUAGE_CREDITS[:1]
    if (ROOT / LANGUAGE_CONTEXT).is_file():
        credits = (*LANGUAGE_CREDITS, "inputs-context.json")
    for name in credits:
        shutil.copyfile(lang / name, output / name)
    if (ROOT / FIELD_MODEL).is_file():
        # Only the learned geometry constants use these captures. Never
        # include source images, text labels or the source browser profile.
        web = ROOT / "training/web"
        dest = output / "WebTraining"
        dest.mkdir()
        for name in ("NOTICE", "sources.json"):
            shutil.copyfile(web / name, dest / name)
        for name in ("CC0-1.0", "CHROMIUM_LICENSE", "PHOTOS.txt", "css-LICENSE",
                     "en-LICENSE", "ja-LICENSE", "ko-LICENSE"):
            shutil.copyfile(web / "licenses" / name, dest / name)
    for filename in ("LICENSE-APACHE-2.0", "NOTICE"):
        shutil.copyfile(ROOT / "tools/scene" / filename, output / f"scene-{filename}")
    # Embedders collect Rust and dependency licenses from their own linked
    # artifacts. The standalone CLI lockfile would describe a different build.
    if not runtime_only:
        cargo_notices(ROOT, "sokol-ocr", targets, output)


def cargo_notices(root, package, targets, output):
    """Add the Rust toolchain and linked registry dependency notices for a host build."""
    # Some crates ship a license expression with a link to the monorepo
    # instead of including its license text in the .crate archive.
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    rust_docs = Path(sysroot) / "share/doc/rust"
    shutil.copyfile(rust_docs / "COPYRIGHT-library.html", output / "COPYRIGHT-library.html")
    for name in ("Apache-2.0", "MIT"):
        shutil.copyfile(rust_docs / "licenses" / (name + ".txt"), output / (name + ".txt"))

    # Keep upstream text verbatim, deduplicating identical license bodies.
    index, documents = [], {}
    for (name, version), dep in sorted(cargo_packages(root, package, targets).items()):
        # Path and Git dependencies carry their own notices, including
        # Sokol's model and project credits. They have no crates.io archive.
        if dep["source"] is None or dep["source"].startswith("git+"):
            continue
        base = Path(dep["manifest_path"]).parent
        files = []
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if (not LICENSE_NAME.fullmatch(path.name)
                    and not (name == "epaint_default_fonts" and path.suffix == ".txt")
                    and str(path) != dep["license_file"]):
                continue
            if path.suffix.lower() in (".c", ".rs", ".h", ".py", ".cpp"):
                continue
            digest = sha(path)
            documents[digest] = path
            files.append(f"{path.relative_to(base)} [{digest}]")
        license_id = dep["license"] or "See accompanying text"
        if not files and not ("Apache-2.0" in license_id or license_id == "MIT"):
            raise ValueError(f"Missing license for {name} {version} ({license_id})")
        index.extend([f"{name} {version} — {license_id}", ", ".join(dep["authors"]),
                      f"https://crates.io/crates/{name}/{dep['version']}",
                      f"https://static.crates.io/crates/{name}/{name}-{dep['version']}.crate"])
        index.extend(files or ["See standard MIT.txt or Apache-2.0.txt as applicable."])
        index.append("")
    with (output / "Cargo.txt").open("wb") as stream:
        stream.write("\n".join(index).encode())
        for digest, path in sorted(documents.items()):
            stream.write(f"\n\n[{digest}]\n\n".encode())
            stream.write(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-target", action="store_true")
    parser.add_argument("--verify-packs", type=Path, nargs=2, metavar=("DIR", "RECEIPT"))
    parser.add_argument("--model-id", action="store_true")
    parser.add_argument("--expected-model")
    parser.add_argument("--sme-slice", type=Path)
    parser.add_argument("--calibration", type=Path, default=os.getenv("SOKOL_BUILD_CALIBRATION"))
    parser.add_argument("--runtime-only", action="store_true",
                        help="stage only model assets and credits for an embedding app, without Rust tools")
    parser.add_argument("product", choices=("sokol-ocr",), nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()
    if args.cli_target:
        print(cli_target())
        return
    if args.verify_packs:
        directory, manifest = args.verify_packs
        pinned = read(manifest)
        files = copy_packs(directory.resolve())
        digest = packs_digest(files)
        if pinned["sha256"] != digest or pinned["files"] != files:
            raise ValueError("Reader assets differ from the selected release")
        print(digest)
        return
    receipt = model()
    training = ROOT / "models/PrimaryTraining"
    primary = primary_credits(training, receipt)
    if primary:
        receipt["primary_training_sha256"] = primary["training.json"]
    model_id = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    if args.model_id:
        print(model_id)
        return
    if not args.product or not args.output or not args.targets:
        parser.error("Provide the product, resource directory and Rust targets")
    if args.expected_model and args.expected_model != model_id:
        raise ValueError("Model changed while building. Rerun after export completes.")
    if args.calibration:
        report = read(args.calibration)
        if (int(report["model_step"]) != receipt["step"]
                or report["checkpoint_sha256"] != receipt["checkpoint_sha256"]):
            raise ValueError("Stale device calibration")
        receipt["calibration"] = {key: report[key] for key in ("inference_key", "selected")}
    receipt.update(product=args.product, targets=args.targets)
    if args.runtime_only:
        receipt["runtime_only"] = True
    else:
        receipt["cargo_lock_sha256"] = sha(ROOT / "Cargo.lock")
    if args.sme_slice:
        # The compiler can decline the optional M4 object. The linked binary
        # records what was actually built, independent of this host's CPU.
        included = "aarch64-apple-darwin" in args.targets and "_sokol_router_sme" in subprocess.check_output(
            ["xcrun", "nm", "-arch", "arm64", "-j", args.sme_slice], text=True
        ).splitlines()
        receipt["sme_router"] = {"requested": True, "arm64_kernel": included}
        print("Router: " + ("arm64 with an SME2 runtime check" if included else "portable only"))
    args.output.mkdir(parents=True, exist_ok=True)
    # Failed verification must not leave a loadable but incomplete pack in a
    # host's resources. Publish its receipt last in a fresh destination.
    for name in ("Notices", "SokolPacks", "SokolBuild.json"):
        target = args.output / name
        if target.exists() or target.is_symlink():
            parser.error(f"Choose a fresh resource directory. Already present: {target}")
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".sokol-") as work:
        stage = Path(work)
        stage_resources(stage, args, receipt, primary, training)
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "SokolBuild.json"):
            path.rename(args.output / path.name)
    print(f"{args.product}: model {receipt['step']}, {receipt['alphabet_classes']} classes, "
          f"{len(receipt['packs_sha256'])} additional pack files")


def stage_resources(stage, args, receipt, primary, training):
    notices(stage / "Notices", args.targets, args.runtime_only)
    for name, digest in primary.items():
        path = stage / "Notices" / "Primary" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(training / name, path)
        if sha(path) != digest:
            raise ValueError(f"Primary training notice changed while copying: {name}")
    receipt["notices_sha256"] = {
        path.relative_to(stage).as_posix(): sha(path)
        for path in sorted((stage / "Notices").rglob("*")) if path.is_file()
    }
    packs = os.getenv("SOKOL_PACKS_DIR")
    receipt["packs_sha256"] = copy_packs(Path(packs).resolve(), stage / "SokolPacks") if packs else {}
    if packs:
        receipt["packs_digest"] = packs_digest(receipt["packs_sha256"])
        expected = os.getenv("SOKOL_EXPECTED_PACKS_DIGEST")
        if expected:
            approved = {expected}
        else:
            approved = {read(ROOT / "models/training/packs-native24.json")["sha256"],
                        *read(ROOT / "tools/world/v4.json")["packs"].values()}
        if receipt["packs_digest"] not in approved:
            raise ValueError("Reader assets differ from the selected release")
        if not args.runtime_only:
            prewarm_launcher(stage)
    (stage / "SokolBuild.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prewarm_launcher(stage):
    # Session::open prepares the primary and all native specialists before
    # reading stdin. Immediate EOF specializes every model without user pixels.
    path = stage / "sokol-prewarm"
    path.write_text("""#!/bin/sh
set -eu
[ "$#" -eq 0 ] || { echo "Usage: sokol-prewarm" >&2; exit 2; }
dir=$(CDPATH='' cd -- "$(/usr/bin/dirname "$0")" && pwd -P)
/usr/bin/codesign --verify --strict "$dir/sokol"
echo "Preparing Sokol screen readers in this account's Core ML cache..." >&2
"$dir/sokol" --device coreml --world-packs "$dir/SokolPacks" --stream --warm </dev/null
echo "Sokol screen readers prepared." >&2
""", encoding="utf-8")
    path.chmod(0o755)


if __name__ == "__main__":
    main()
