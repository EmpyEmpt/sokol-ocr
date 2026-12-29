"""Measure resident Tesseract on the English subset of the AppKit comparison."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns
import unicodedata

HERE = Path(__file__).resolve().parent


def capture(compare, reader, tessdata, tmp, images):
    modes = ("3", "11")
    pipes, results = {}, {}
    with ExitStack() as stack:
        for mode in modes:
            launch = perf_counter_ns()
            pipe = stack.enter_context(
                subprocess.Popen(
                    [reader, tessdata, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE
                )
            )
            pipes[mode] = pipe
            pages = {}
            results["psm" + mode] = dict(psm=int(mode), pages=pages)
            for i, (name, image) in enumerate(images.items()):
                ms, end, lines, _ = compare.ask(pipe, tmp, image, i, "tesseract")
                if i == 0:
                    results["psm" + mode]["launch_ms"] = (end - launch) / 1e6
                pages[name] = dict(first_ms=ms, lines=lines, warm_ms=[], changed_passes=[])
        for r in range(compare.REPEATS):
            for i, (name, image) in enumerate(images.items()):
                for mode in modes if (r + i) % 2 == 0 else modes[::-1]:
                    ident = (r + 1) * len(images) + i
                    ms, _, lines, _ = compare.ask(pipes[mode], tmp, image, ident, "tesseract")
                    page = results["psm" + mode]["pages"][name]
                    page["warm_ms"].append(ms)
                    if lines != page["lines"]:
                        page["changed_passes"].append(r + 1)
        for pipe in pipes.values():
            pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError("Tesseract exited with an error")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, required=True, help="compiled tesseract.mm")
    parser.add_argument("--appkit", type=Path, default=HERE, help="directory with compare.py")
    parser.add_argument("--fresh", type=Path, required=True, help="generated PNGs and manifests")
    parser.add_argument("--freeze", type=Path, help="default <appkit>/freeze.sha256")
    parser.add_argument("-o", type=Path, required=True, help="new report")
    args = parser.parse_args()
    if args.o.exists():
        parser.error("Choose a new report filename")
    reader = args.reader.resolve(strict=True)
    spec = spec_from_file_location("compare", args.appkit / "compare.py")
    compare = module_from_spec(spec)
    spec.loader.exec_module(compare)
    freeze = args.freeze or args.appkit / "freeze.sha256"

    def read(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    tessdata = Path(read("pkg-config", "--variable=datadir", "tesseract")) / "tessdata"
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        images, truth, languages = compare.fresh_scenes(tmp, args.fresh, freeze)
        images = {k: v for k, v in images.items() if v["group"] == "en"}
        report = dict(
            os=read("sw_vers", "-productVersion"),
            build=read("sw_vers", "-buildVersion"),
            chip=read("sysctl", "-n", "machdep.cpu.brand_string"),
            ram_bytes=int(read("sysctl", "-n", "hw.memsize")),
            tesseract=read("pkg-config", "--modversion", "tesseract"),
            leptonica=read("pkg-config", "--modversion", "lept"),
            language="eng",
            oem="default",
            unicode=unicodedata.unidata_version,
            images=images,
            sha256={
                path.name: compare.digest(path)
                for path in (
                    Path(__file__),
                    HERE / "tesseract.mm",
                    args.appkit / "compare.py",
                    reader,
                    tessdata / "eng.traineddata",
                    freeze,
                )
            },
        )
        report["started"] = datetime.now(timezone.utc).isoformat()
        report["readers"] = capture(compare, reader, tessdata, tmp, images)
        report["finished"] = datetime.now(timezone.utc).isoformat()
        # Limit the summary to the measured subset after validating the complete freeze.
        compare.GROUPS = ("en",)
        compare.summarize(report["readers"], truth, images, languages)
        with args.o.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False, ensure_ascii=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
