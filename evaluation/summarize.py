"""Recompute the archived benchmark tables from the adjacent numerical data."""

from csv import DictReader
from pathlib import Path
from statistics import mean, median, quantiles


def rows(filename):
    with Path(__file__).with_name(filename).open(encoding="utf-8", newline="") as stream:
        return list(DictReader(stream))


def micro_f1(group, reader):
    # The upstream directory scorer adds epsilon to all three denominators.
    hits = int(group[reader + "_hits"])
    precision = hits / (int(group[reader + "_predicted"]) + 1e-9)
    recall = hits / (int(group["expected"]) + 1e-9)
    return 2 * precision * recall / (precision + recall + 1e-9)


def recognition():
    groups = rows("cc-ocr-v2.csv")
    documents = rows("documents.csv")
    for reader in ("sokol", "vision"):
        f1 = mean(micro_f1(group, reader) for group in groups)
        print(f"CC-OCR V2  {reader:7} {f1:.2%} over {len(groups)} groups")
        for task in ("MDPBench", "MORE"):
            scores = [
                (int(row[reader + "_count"]), float(row[reader + "_similarity"]))
                for row in documents if row["task"] == task
            ]
            count = sum(n for n, _ in scores)
            similarity = sum(n * score for n, score in scores) / count
            print(f"{task:10} {reader:7} {similarity:.2%} over {count} scored inputs")
    ahead = sum(micro_f1(g, "vision") > micro_f1(g, "sokol") for g in groups)
    print(f"Vision led in {ahead}/{len(groups)} CC-OCR V2 groups")


def latency():
    pairs = rows("paired-times.csv")
    for reader in ("sokol_page", "sokol_screen", "vision"):
        ms = [int(pair[reader + "_ns"]) / 1e6 for pair in pairs]
        p95 = quantiles(ms, n=100, method="inclusive")[94]
        print(f"{reader:12} median {median(ms):.2f} ms, p95 {p95:.2f} ms")
    ratios = [int(pair["vision_ns"]) / int(pair["sokol_page_ns"]) for pair in pairs]
    sooner = sum(ratio > 1 for ratio in ratios)
    print(f"Median paired Vision / Sokol page ratio {median(ratios):.2f}x")
    print(f"Sokol page finished sooner on {sooner}/{len(pairs)} inputs")


if __name__ == "__main__":
    recognition()
    latency()
