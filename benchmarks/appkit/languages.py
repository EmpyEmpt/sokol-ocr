"""Measure language tags on the 96 frozen AppKit screens in one untimed Sokol pass."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unicodedata import normalize

# The guide uses isolated Python (-I), which omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare

COMMAND = "./sokol --angles --stream --world-packs SokolPacks --device coreml".split()


def summarize(counts):
    matched = counts["matched"]
    return dict(
        counts,
        tag_accuracy=counts["tag_correct"] / matched if matched else None,
        joint_recall=counts["joint"] / counts["labels"],
    )


def geometry_pairs(refs, lines):
    # compare.score exposes hits by reference group but keeps the pairing internal.
    # Give each reference its own group and substitute row IDs for prediction text.
    # A hit at ID j reveals its assigned reference without changing the box-only match.
    indexed = [(rect, str(j)) for j, (rect, _) in enumerate(lines)]
    pairs = {}
    for j in range(len(lines)):
        candidates = [(rect, str(j)) for rect, _ in refs]
        hits = defaultdict(Counter)
        counts = compare.score(candidates, indexed, range(len(refs)), hits)
        pairs.update((i, j) for i, row in hits.items() if row["exact"])
        if len(pairs) == counts["matched"]:
            break
    return pairs


def measure(dist, tmp, images, truth, languages):
    groups, by_language = defaultdict(Counter), defaultdict(Counter)
    confusions, examples = Counter(), Counter()
    with subprocess.Popen(COMMAND, cwd=dist, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as pipe:
        for i, (name, image) in enumerate(images.items()):
            # Share the exact request, cache and backend checks. Discard timing fields.
            _, _, lines, reply = compare.ask(pipe, tmp, image, i, "coreml")
            refs, codes = truth[name], languages[name]
            totals = groups["all"], groups[image["group"]]
            pairs = geometry_pairs(refs, lines)
            for total in totals:
                total.update(screens=1, predictions=len(lines), extras=len(lines) - len(pairs))
            for index, (code, (_, original)) in enumerate(zip(codes, refs)):
                j = pairs.get(index)
                line = reply["lines"][j] if j is not None else {}
                tag = line.get("language") or "und"
                text_ok = j is not None and normalize("NFC", original) == normalize("NFC", line["text"])
                correct = j is not None and tag == code
                for target in (*totals, by_language[code]):
                    target.update(
                        labels=1, matched=int(j is not None), exact=int(text_ok),
                        tag_correct=int(correct), joint=int(text_ok and correct),
                        und=int(j is not None and tag == "und"), mul=int(tag == "mul"),
                        ambiguous=int(line.get("language_ambiguous", False)),
                    )
                if j is not None and not correct:
                    confusions[(code, tag)] += 1
                    if text_ok:
                        examples[(code, tag, original)] += 1
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Sokol exited with an error")
    return dict(
        summary={group: summarize(groups[group]) for group in ("all", *compare.GROUPS)},
        reference_languages={code: summarize(row) for code, row in sorted(by_language.items())},
        confusions=[
            dict(reference=a, predicted=b, count=n) for (a, b), n in confusions.most_common()
        ],
        frequent_wrong_tags_on_exact_text=[
            dict(reference=a, predicted=b, text=text, count=n)
            for (a, b, text), n in examples.most_common(10)
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="directory containing the V4 Sokol reader")
    parser.add_argument("--fresh", type=Path, required=True, help="rendered 96-screen directory")
    parser.add_argument("--freeze", type=Path, help="default <fresh>/../freeze.sha256")
    parser.add_argument("-o", type=Path, required=True, help="new JSON report")
    args = parser.parse_args()
    if args.o.exists():
        parser.error("Choose a new report filename")
    dist = args.dist.resolve(strict=True)
    freeze = args.freeze or args.fresh.parent / "freeze.sha256"
    with tempfile.TemporaryDirectory(dir=args.o.resolve().parent) as work:
        tmp = Path(work)
        images, truth, languages = compare.fresh_scenes(tmp, args.fresh, freeze)
        report = dict(
            command=COMMAND, package=compare.package(dist),
            sha256={p.name: compare.digest(p) for p in (
                Path(__file__), Path(compare.__file__), dist / "sokol", dist / "SokolBuild.json",
                freeze, args.fresh / "labels.jsonl", args.fresh / "screens.jsonl",
            )},
            metrics={
                "tag_accuracy": "Correct line language / geometry matches (one-to-one IoU >= 0.5).",
                "joint_recall": "Geometry, NFC-exact text and correct language / all labels.",
                "coverage": "Includes headers and ambiguous tags. Missing, und and mul are misses.",
            },
            **measure(dist, tmp, images, truth, languages),
        )
    with args.o.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    for group, row in report["summary"].items():
        print(f"{group:8} {row['tag_correct']}/{row['matched']} tags  "
              f"{row['joint']}/{row['labels']} joint")


if __name__ == "__main__":
    main()
