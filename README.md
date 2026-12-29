<p align="center">
  <img src="docs/images/sokol.svg" width="100%" alt="Sokol OCR — Local text recognition for Mac">
</p>

<p align="center">
  <strong>Read 16 languages on Windows and 24 on Mac. Get text, word boxes and language tags offline.</strong>
</p>

<p align="center">
  <a href="https://github.com/EmpyEmpt/sokol-ocr/releases/latest/download/Sokol-OCR-Windows-x64.zip"><strong>Download for Windows x64</strong></a> ·
  <a href="https://github.com/EmpyEmpt/sokol-ocr/releases/latest/download/Sokol-OCR-macOS-world.zip"><strong>Download for Mac</strong></a> ·
  <a href="https://github.com/EmpyEmpt/sokol-ocr/releases/latest/download/Sokol-Swift-macOS.zip">Swift package</a> ·
  <a href="MODEL_CARD.md">Model card</a> ·
  <a href="REPORT.md">Benchmarks</a> ·
  <a href="docs/build-best.md">Build locally</a> ·
  <a href="LICENSE">MIT</a>
</p>

Sokol is a Rust OCR engine for finding text on screen. Locate a menu item, extract text from a table or follow a changing window. The [weights](models/) ship with the code.

[Windows builds](docs/windows.md) include a 16-language CPU reader. The 24-language package and the measurements below are for macOS.

## Why use Sokol on a Mac?

On **96 synthetic Mac windows**, Sokol found more exact labels than Apple Vision Accurate. Its median speedup across paired images was **16.4×**. On 24 windows showing all 24 languages at once, Sokol read **695 of 696** labels exactly.

| Reader | Median | Exact labels |
| --- | ---: | ---: |
| **Sokol V4** | **4.68 ms** | **93.00%** |
| Vision Accurate | 78.11 ms | 84.02% |
| Vision Fast | 30.28 ms | 34.81% |

Apple M4, 16 GiB. Full PNG to parsed JSON, 960 warm requests per reader. Sokol matched 2,020 of 2,172 labels. Its p95 was **6.70 ms**. Vision Accurate won on Russian-only windows and three public document tasks. Vision Fast reported support for six languages on this Mac.

Across **24,000 previously evaluated screens**, with 1,000 per language, Sokol read **97.95%** of lines exactly. On 1,000 crowded screens with all 24 languages together, that fell to **91.33%**. Illustrations can trigger false text.

[Full comparison](REPORT.md) · [Raw measurements](benchmarks/appkit/results/screens-96.json) · [Larger screen sets](benchmarks/scale/)

## Try a screenshot

Download the [universal CLI](https://github.com/EmpyEmpt/sokol-ocr/releases/latest) for macOS 13+ on Apple silicon or Intel. Extract the ZIP and keep the model directories next to `sokol`. The release is ad hoc signed. From the extracted folder, run

```sh
./sokol window.png
./sokol window.png --angles --json
./sokol window.png --overlay boxes.png
```

Prefer a source build? Rust 1.95+, Python 3.9+ and Xcode Command Line Tools are enough to run the [inference script](infer.py). The first invocation builds the CLI.

```sh
git clone --depth 1 https://github.com/EmpyEmpt/sokol-ocr.git
cd sokol-ocr
python3 infer.py examples/commands.png --overlay boxes.png
```

<p align="center">
  <a href="examples/commands.png"><img src="docs/images/commands-ocr.png" width="760" alt="Sokol's line and word overlay on a fictional command palette showing Copy the link in 24 languages"></a>
</p>

Three lines from [this example](examples/commands.png), with coordinates in the original image, measured from the top left.

| Text | Language | Script | x, y, width, height |
| --- | --- | --- | --- |
| Скопировать ссылку | `ru` | `Cyrl` | `103, 170, 142, 13` |
| نسخ الرابط | `ar` | `Arab` | `770, 220, 60, 15` |
| Copy the link | `en` | `Latn` | `445, 322, 85, 14` |

## Keep a window in view

For an agent, start one process and send one JSON object per line. The `--warm` flag prepares the readers before the first request. The next request can reuse unchanged text. Reset the stream when the source changes.

```sh
./sokol --device coreml --stream --incremental --warm
```

```jsonl
{"id":1,"path":"first.png","reset":true}
{"id":2,"path":"second.png"}
```

The [stream guide](docs/quick-start.md#read-a-changing-window) covers prewarming and changed regions. To tune the engine for your Mac, run `python3 -I tools/build-best.py --v4`. For scans and dense pages, try `./sokol scan.png --page --json`.

## Embed the reader

| Interface | Start here |
| --- | --- |
| **Rust** | [Engine and Frame](src/lib.rs) · [Read a batch of regions](examples/region-batch.rs) |
| **Swift** | [Use the OCRReader actor](bindings/swift/) · [Prebuilt XCFramework](https://github.com/EmpyEmpt/sokol-ocr/releases/latest/download/Sokol-Swift-macOS.zip) |
| **C / C++** | [Stable C interface](bindings/c/) · [ImageIO example](bindings/c/examples/read-image.c) |
| **Shell / Python** | [CLI recipes](docs/quick-start.md) · [Inference script](infer.py) |

The [model card](MODEL_CARD.md) lists the languages, architecture, provenance and limits of each reader. The [benchmark kit](benchmarks/appkit/) includes the renderer, scoring code, raw measurements and frozen inputs.

## License

The original Sokol code and model weights are available under the [MIT License](LICENSE), including for commercial use. Keep the copyright and license notice when redistributing them. See [third-party credits](THIRD_PARTY.md) for the conditions that apply to other components.
