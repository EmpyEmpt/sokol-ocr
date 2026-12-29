# Read a screenshot with Sokol OCR

macOS 13 or later · Apple silicon and Intel · No account or network service

From the folder containing `sokol`, substitute your image for `window.png`. PNG, JPEG, WebP and TIFF are supported. The first command prints plain text. The second returns machine-readable lines, words and pixel coordinates.

```sh
./sokol window.png
./sokol window.png --angles --json
./sokol window.png --overlay review.png
```

The overlay draws line boxes in cyan and word boxes in orange. Choose a new output filename. All boxes use **original image pixels**, measured from the top left. The right and bottom edges are exclusive. Divide by the display scale before sending a point to an API that expects logical coordinates.

Keep the extracted directory together. The Mac release is ad hoc signed and has no Apple notarization. Verify the archive against the published SHA-256 manifest. If your Mac requires notarized downloads, [build locally](https://github.com/EmpyEmpt/sokol-ocr/blob/main/docs/build-best.md).

## Pick the input

| Input | Run |
| --- | --- |
| A small rectangular area | `./sokol window.png --region 24,60,320,36 --json` |
| A single horizontal label | `./sokol label.png --line` |
| A rotated or stepped caption | `./sokol board.png --angles --json` |
| Text on a shallow slope | `./sokol board.png --angles --tilt --json` |
| Scan or dense page in the full V4 package | `./sokol scan.png --page --json` |
| Very large scan, with a resolution cap | `./sokol scan.png --page --max-edge 3600 --json` |
| Raw output without contextual corrections | `./sokol code.png --literal` |
| Latin or Cyrillic on CPU only | `./sokol window.png --embedded --device cpu` |

A lower edge cap saves memory and can lose small text. Oversized progressive JPEGs require explicit `--large-progressive` on macOS and can consume hundreds of megabytes. For a low-memory PNG read, try `--embedded --compact`. It trades speed for a smaller decode buffer.

## Use all 24 languages

The main model reads 16 languages. The release includes local specialists for Chinese, Japanese, Korean, Arabic, Hebrew, Hindi, Bengali and Thai. With `SokolBuild.json` and `SokolPacks/` beside the executable, Auto and Core ML discover the packs at startup. Look for `"recognizer":"sokol+local-packs"` in full-image JSON. To require the directory explicitly, run

```sh
./sokol window.png --world-packs ./SokolPacks --device coreml --angles --json
```

Use `--device coreml-cpu` for all 24 languages on CPU. The standalone `--device cpu` and `--device metal` use the embedded reader. Check short identifiers, lookalike letters, punctuation and language estimates before acting on them.

## Read a changing window

For one image, the default Auto mode can start on CPU. For many, prepare the screen models once on the target Mac, then keep one process alive. Core ML may take seconds to prepare new models. The packaged helper works on blank data and does not need screen access.

```sh
./sokol-prewarm
./sokol --device coreml --stream --incremental --warm
```

Write one JSON object per line to standard input. Each request gets one JSON reply. Close standard input to exit.

```jsonl
{"id":1,"path":"first.png","reset":true}
{"id":2,"path":"second.png"}
```

The engine retains the last frame and recognized text in memory. Use `reset` when switching windows. A `dirty` array of changed rectangles is optional. Only supply it if it covers **every** change in region-local pixels. Omit it to compare the pixels automatically. Protect files, replies and overlays like the original screenshot.

[Project](https://github.com/EmpyEmpt/sokol-ocr) · [Model card](https://github.com/EmpyEmpt/sokol-ocr/blob/main/MODEL_CARD.md) · [Performance report](https://github.com/EmpyEmpt/sokol-ocr/blob/main/REPORT.md)
