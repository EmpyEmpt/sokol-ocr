"""Measure resident Sokol and Vision readers on bundled or newly rendered AppKit scenes."""

import argparse
from collections import Counter, defaultdict
import csv
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import platform
import signal
from statistics import median
import struct
import subprocess
import tempfile
from time import perf_counter_ns
import unicodedata
from unicodedata import normalize

HERE = Path(__file__).resolve().parent
REPEATS = 10
KEYS = ("x", "y", "width", "height")
GROUPS = ("en", "ru", "mixed", "all24")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(dist):
    receipt = json.loads((dist / "SokolBuild.json").read_bytes())
    for directory, key in [("SokolPacks", "packs"), ("FastRows.mlpackage", "fast_rows")]:
        root = dist / directory
        files = {
            f.relative_to(root).as_posix(): digest(f)
            for f in root.rglob("*")
            if f.is_file() and f.name != ".DS_Store"
        }
        if not files or files != receipt[key + "_sha256"]:
            raise ValueError(f"{directory} differs from SokolBuild.json")
    pins = json.loads(Path("tools/world/v4.json").read_bytes())
    if (
        receipt["checkpoint_sha256"] != pins["primary_checkpoint_sha256"]
        or receipt["packs_digest"] != pins["packs"]["printCJK-351800"]
        or receipt["step"] != 311500
        or receipt["fast_rows_step"] != 311500
    ):
        raise ValueError("Build the regular --v4 distribution")
    return {
        k: receipt[k] for k in ("checkpoint_sha256", "step", "packs_digest", "fast_rows_digest")
    }


def scenes(tmp):
    images, truth = {}, {}
    root = Path("examples")
    for group in ("fixtures", "reserved"):
        for tsv in sorted((root / group).glob("*.tsv")):
            with tsv.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                    name = group + "/" + row.get("image", tsv.stem + ".png")
                    truth.setdefault(name, []).append(
                        (tuple(int(row[k]) for k in KEYS), row["text"])
                    )
                    if name not in images:
                        data = (root / name).read_bytes()
                        index = len(images)
                        (tmp / f"{index}.png").write_bytes(data)
                        images[name] = dict(
                            index=index,
                            size=struct.unpack(">II", data[16:24]),
                            png=digest(tmp / f"{index}.png"),
                            tsv=digest(tsv),
                        )
    if len(images) != 12 or sum(map(len, truth.values())) != 238:
        raise ValueError("Expected the original twelve AppKit screens and 238 labels")
    return images, truth


def fresh_scenes(tmp, root, freeze):
    """Verify all 96 images and both manifests before creating opaque file aliases."""
    expected = {f"{g}-{i:02}.png": g for g in GROUPS for i in range(1, 25)}
    frozen = {}
    for line in freeze.read_text(encoding="utf-8").splitlines():
        value, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if name in frozen:
            raise ValueError(f"Duplicate frozen file {name}")
        frozen[name] = value
    if set(frozen) != set(expected) | {"labels.jsonl", "screens.jsonl"}:
        raise ValueError("Expected 96 PNGs plus labels.jsonl and screens.jsonl in the freeze")

    def verified(name):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != frozen[name]:
            raise ValueError(f"Different bytes for {name}")
        return data

    meta = {}
    for line in verified("screens.jsonl").splitlines():
        row = json.loads(line)
        name = row.pop("file")
        if name in meta or expected[name] != row["group"]:
            raise ValueError(f"Duplicate or incorrect screen group for {name}")
        meta[name] = row
    truth, languages = defaultdict(list), defaultdict(list)
    for line in verified("labels.jsonl").splitlines():
        row = json.loads(line)
        name = row["file"]
        truth[name].append((tuple(row[k] for k in ("x", "y", "w", "h")), row["text"]))
        languages[name].append(row["lang"])
    if set(meta) != set(expected) or set(truth) != set(expected):
        raise ValueError("Screen and label inventories must cover all 96 images")

    images = {}
    for index, name in enumerate(sorted(expected, key=frozen.get)):
        data = verified(name)
        size = struct.unpack(">II", data[16:24])
        if size != (meta[name]["width"], meta[name]["height"]):
            raise ValueError(f"Unexpected dimensions for {name}")
        (tmp / f"{index}.png").write_bytes(data)
        images[name] = dict(index=index, size=size, png=frozen[name], **meta[name])
    return images, truth, languages


def tokens(lines):
    """Page-local bag of NFC tokens. Line breaks act as whitespace."""
    counts = Counter()
    for _, text in lines:
        unit = ""
        word = False
        for ch in normalize("NFC", text):
            kind = unicodedata.category(ch)[0]
            if kind == "M" and unit:
                unit += ch
                continue
            separate = unicodedata.name(ch, "").startswith(
                ("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL ", "THAI ", "IDEOGRAPHIC ")
            )
            join = kind in ("L", "N") and not separate
            if unit and not (word and join):
                counts[unit] += 1
                unit = ""
            if not ch.isspace():
                unit += ch
            word = join
        if unit:
            counts[unit] += 1
    return counts


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    dx = max(0, min(x + w, u + p) - max(x, u))
    dy = max(0, min(y + h, v + q) - max(y, v))
    return dx * dy / (w * h + p * q - dx * dy)


def score(refs, lines, languages=None, by_language=None):
    # At IoU >= 0.5 there are few conflicting assignments on these small layouts.
    # Retain only occupied predictions that a later reference could still match.
    edges = [
        [(j, overlap) for j, (box, _) in enumerate(lines) if (overlap := iou(rect, box)) >= 0.5]
        for rect, _ in refs
    ]
    future = [0] * (len(edges) + 1)
    for i in reversed(range(len(edges))):
        future[i] = future[i + 1] | sum(1 << j for j, _ in edges[i])

    @lru_cache(None)
    def best(i, used):
        if i == len(edges):
            return 0, 0, ()
        winner = best(i + 1, used & future[i + 1])
        for j, overlap in edges[i]:
            if used & (1 << j):
                continue
            n, total, pairs = best(i + 1, (used | (1 << j)) & future[i + 1])
            candidate = n + 1, total + overlap, ((i, j),) + pairs
            if candidate[:2] > winner[:2]:
                winner = candidate
        return winner

    matched, _, pairs = best(0, 0)
    hits = {i for i, j in pairs if normalize("NFC", refs[i][1]) == normalize("NFC", lines[j][1])}
    counts = dict(
        labels=len(refs),
        predictions=len(lines),
        matched=matched,
        exact=len(hits),
        missed=len(refs) - matched,
        wrong=matched - len(hits),
        extras=len(lines) - matched,
    )
    if languages is not None:
        actual, predicted = tokens(refs), tokens(lines)
        counts.update(
            reference_tokens=sum(actual.values()),
            predicted_tokens=sum(predicted.values()),
            matched_tokens=sum((actual & predicted).values()),
        )
        paired = dict(pairs)
        for i, lang in enumerate(languages):
            by_language[lang].update(labels=1, matched=int(i in paired), exact=int(i in hits))
    return counts


def ask(pipe, tmp, image, ident, backend):
    request = dict(id=ident, path=str(tmp / f"{image['index']}.png"), reset=True)
    data = json.dumps(request).encode() + b"\n"
    # A stalled framework call must invalidate the run instead of dropping
    # a slow image or leaving the remaining persistent readers blocked.
    def timed_out(_signum, _frame):
        raise TimeoutError(f"{backend}, request {ident}, image {image['index']} exceeded 60 s")

    previous = signal.signal(signal.SIGALRM, timed_out)
    try:
        signal.alarm(60)
        start = perf_counter_ns()
        pipe.stdin.write(data)
        pipe.stdin.flush()
        reply = json.loads(pipe.stdout.readline())
        end = perf_counter_ns()
    except TimeoutError:
        pipe.kill()
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    if reply.get("id") != ident or "error" in reply:
        raise RuntimeError(f"{backend}, request {ident}: {reply.get('error', 'wrong id')}")
    if (
        (reply["width"], reply["height"]) != image["size"]
        or reply["backend"] != backend
        or reply.get("cache") is not None
    ):
        raise ValueError(f"Unexpected image size, backend, or frame reuse in {backend}")
    if backend.startswith("coreml") and not (
        reply["recognizer"] == "sokol+local-packs"
        and reply["angles"]
        and reply["detector"] == "layout"
    ):
        raise ValueError("Unexpected Sokol profile")
    lines = [(tuple(row["rect"][k] for k in KEYS), row["text"]) for row in reply["lines"]]
    return (end - start) / 1e6, end, lines, reply


def collect(dist, tmp, images):
    base = ["--angles", "--stream", "--world-packs", "SokolPacks", "--device"]
    commands = {
        "sokol": ["./sokol", *base, "coreml"],
        "sokol-cpu": ["./sokol", *base, "coreml-cpu"],
        "sokol-rows": ["./sokol", *base, "coreml", "--model", "FastRows.mlpackage"],
        "vision-fast": ["vision", "fast"],
        "vision-accurate": ["vision", "accurate"],
    }
    names = list(commands)
    backends, pipes, results = {}, {}, {}
    with ExitStack() as stack:
        for name, cmd in commands.items():
            vision = name.startswith("vision-")
            backends[name] = name if vision else cmd[cmd.index("--device") + 1]
            argv = [tmp / "vision", cmd[1]] if vision else cmd
            launch = perf_counter_ns()
            pipe = stack.enter_context(
                subprocess.Popen(argv, cwd=dist, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            )
            pipes[name] = pipe
            pages = {}
            results[name] = dict(command=cmd, backend=backends[name], pages=pages)
            # Launch and prime the entire set before starting the next worker.
            for i, (file, image) in enumerate(images.items()):
                ms, end, lines, reply = ask(pipe, tmp, image, i, backends[name])
                if i == 0:
                    results[name].update(
                        launch_ms=(end - launch) / 1e6,
                        model_step=reply.get("model_step"),
                        supported=reply.get("supported"),
                    )
                pages[file] = dict(first_ms=ms, lines=lines, warm_ms=[], changed_passes=[])
        # Each reader goes first twice per image, once in each direction.
        for r in range(REPEATS):
            order = names if r < len(names) else names[::-1]
            for i, (file, image) in enumerate(images.items()):
                shift = (r + i) % len(names)
                for name in order[shift:] + order[:shift]:
                    pages = results[name]["pages"]
                    ident = (r + 1) * len(images) + i
                    ms, _, lines, _ = ask(pipes[name], tmp, image, ident, backends[name])
                    pages[file]["warm_ms"].append(ms)
                    if lines != pages[file]["lines"]:
                        pages[file]["changed_passes"].append(r + 1)
        for pipe in pipes.values():
            pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError("Reader exited with an error")
    return results


def summarize(results, truth, images, languages):
    fresh = languages is not None
    for reader in results.values():
        by_language = defaultdict(Counter)
        for file, page in reader["pages"].items():
            codes = languages[file] if fresh else None
            page.update(
                counts=score(truth[file], page["lines"], codes, by_language),
                median_ms=median(page["warm_ms"]),
            )
        if fresh:
            reader["reference_languages"] = dict(sorted(by_language.items()))
    for name, reader in results.items():
        reader["summary"] = {}
        groups = GROUPS if fresh else ("fixtures", "reserved")
        for group in ("all", *groups):
            pages = {
                f: p
                for f, p in reader["pages"].items()
                if group == "all" or images[f].get("group", f.split("/")[0]) == group
            }
            counts = {
                k: sum(p["counts"][k] for p in pages.values())
                for k in next(iter(pages.values()))["counts"]
            }
            times = sorted(t for p in pages.values() for t in p["warm_ms"])
            ratios = {
                other: median(
                    result["pages"][f]["median_ms"] / p["median_ms"] for f, p in pages.items()
                )
                for other, result in results.items()
                if other != name
            }
            reader["summary"][group] = dict(
                **counts,
                recall=counts["exact"] / counts["labels"],
                precision=counts["exact"] / counts["predictions"]
                if counts["predictions"]
                else None,
                warm_requests=len(times),
                median_ms=median(times),
                p95_ms=times[math.ceil(0.95 * len(times)) - 1],
                median_paired_other_over_this=ratios,
                changed=sum(len(p["changed_passes"]) for p in pages.values()),
            )
            if fresh:
                reader["summary"][group]["token_f1"] = (
                    2
                    * counts["matched_tokens"]
                    / (counts["reference_tokens"] + counts["predicted_tokens"])
                )
        row = reader["summary"]["all"]
        print(
            f"{name:16} {row['median_ms']:7.3f} ms median  {row['p95_ms']:7.3f} ms p95  "
            f"{row['exact']}/{row['labels']} exact  {row['extras']} extras  {row['changed']} changed"
        )
        if fresh:
            for group, summary in reader["summary"].items():
                print(
                    f"  {group:8} {summary['recall']:7.2%} exact  {summary['token_f1']:7.2%} token F1  "
                    f"{summary['median_ms']:7.3f} ms median  {summary['p95_ms']:7.3f} ms p95"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="directory printed by tools/build-best.py --v4")
    parser.add_argument("-o", type=Path, required=True, help="new JSON report")
    parser.add_argument("--fresh", type=Path, help="directory with the 96 PNGs and two manifests")
    parser.add_argument("--freeze", type=Path, help="hash list, default <fresh>/../freeze.sha256")
    args = parser.parse_args()
    if args.freeze and not args.fresh:
        parser.error("--freeze requires --fresh")
    if args.o.exists():
        parser.error("Choose a new report filename")
    dist = args.dist.resolve(strict=True)
    source = HERE / "vision.swift"

    def read(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        subprocess.run(["xcrun", "swiftc", "-O", source, "-o", tmp / "vision"], check=True)
        languages = None
        if args.fresh:
            freeze = args.freeze or args.fresh.parent / "freeze.sha256"
            images, truth, languages = fresh_scenes(tmp, args.fresh, freeze)
        else:
            images, truth = scenes(tmp)
        report = dict(
            os=read("sw_vers", "-productVersion"),
            build=read("sw_vers", "-buildVersion"),
            chip=read("sysctl", "-n", "machdep.cpu.brand_string"),
            ram_bytes=int(read("sysctl", "-n", "hw.memsize")),
            python=platform.python_version(),
            swift=read("xcrun", "swiftc", "--version"),
            package=package(dist),
            images=images,
            sha256={
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    source,
                    tmp / "vision",
                    dist / "sokol",
                    dist / "SokolBuild.json",
                )
            },
        )
        if args.fresh:
            report["corpus"] = dict(
                freeze_sha256=digest(freeze),
                labels_sha256=digest(args.fresh / "labels.jsonl"),
                screens_sha256=digest(args.fresh / "screens.jsonl"),
                unicode=unicodedata.unidata_version,
            )
        report["started"] = datetime.now(timezone.utc).isoformat()
        report["readers"] = collect(dist, tmp, images)
        report["finished"] = datetime.now(timezone.utc).isoformat()
        summarize(report["readers"], truth, images, languages)
        with args.o.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
