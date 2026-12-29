# Tesseract on the English AppKit screens

This comparison covers the same 24 English images as the [larger AppKit run](README.md). It uses the installed English model for every image. Tesseract gets this language choice in advance. The multilingual readers receive no language hints. Treat these numbers as a separate English baseline.

## Recorded results

Apple M4, 16 GiB, macOS 27.2.1 (26B131), Homebrew Tesseract 5.5.6 and Leptonica 1.87.0. The [full report](tesseract.json) includes the English model digest, first responses, line boxes and all warm durations.

| Layout mode | Exact labels | Recall | Precision | Extra lines | Token F1 | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic, PSM 3 | 327/492 | 66.46% | 62.64% | 156 | 91.77% | 58.92 ms | 122.14 ms |
| Sparse, PSM 11 | 356/492 | 72.36% | 55.19% | 207 | 88.47% | 57.46 ms | 107.13 ms |

Sparse mode located and read 29 more labels exactly, but returned 51 additional unpaired lines. Automatic mode recovered more reference tokens. Neither mode changed its line text or geometry across the warm passes.

## Run locally

Use macOS, Xcode Command Line Tools, Python 3.9+, Homebrew Tesseract with English data, Leptonica and pkg-config. Start from the repository root. To time exactly the archived inputs, reuse the existing generated directory and its hash list if available.

```sh
kit=benchmarks/appkit
work="$(mktemp -d)"
swift "$kit/generate.swift" "$work/generated"
xcrun clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation \
  "$kit/tesseract.mm" $(pkg-config --cflags --libs tesseract lept) -o "$work/reader"
python3 -I -B "$kit/tesseract.py" --reader "$work/reader" \
  --fresh "$work/generated" -o "$work/english.json" 2>"$work/reader.log"
```

The [runner](tesseract.py) checks all 96 PNGs and both manifests against [the recorded hashes](freeze.sha256) before selecting English. OS and font changes can alter the render. To measure a new render, make a local hash list as in the main benchmark and pass `--freeze "$work/freeze.sha256"`. Use the same render for all readers.

## Protocol

- Two resident [workers](tesseract.mm) each initialize one Tesseract API with `eng` and `OEM_DEFAULT`. Both segmentation modes are fixed in advance. PSM 3 selects automatic layout analysis. PSM 11 searches for sparse text, a useful alternative for scattered controls. Neither uses orientation and script detection. There is no per-image selection.
- Each request carries an integer ID, a numeric file path and a reset flag. Leptonica decodes the original full-resolution PNG. Tesseract handles image processing with its default options. The adapter returns native text lines and their original-pixel bounding boxes in JSON. It strips line separators, preserves spaces, clears the image and results and resets adaptive classification.
- The [shared scorer](compare.py) grades the first response using identical NFC text at one-to-one box IoU ≥ 0.50. It also computes the same page-local token F1, ignoring order and location. A line containing several controls can have correct words but miss each individual box.
- After that first pass, the workers alternate request order for ten more passes, one request at a time. Each mode contributes 240 warm observations. Time includes file access, PNG decoding, recognition, line extraction, serialization, IPC and Python JSON parsing. The p95 is nearest rank. Model load and the first pass are excluded.
- This is a separate session from the Sokol and Vision comparison. Process order and output formats differ. The Tesseract adapter returns line geometry and text. Sokol also returns word boxes and language tags. The timings describe these workflows on this Mac.
