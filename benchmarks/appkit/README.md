# Compare Sokol V4 and Apple Vision on your Mac

Use a quiet Mac with macOS 13 or later, Xcode Command Line Tools, Rust 1.95+ and Python 3.9+. Run from the repository root. The [runner](compare.py) compiles the [Vision adapter](vision.swift) with `swiftc -O`. Neither benchmark needs a display, screen recording permission or Python packages.

[Results](../../REPORT.md) · [96-screen data](results/screens-96.json) · [Development data](results/development-12.json) · [Language tags](LANGUAGES.md) · [Tesseract](TESSERACT.md)

## Reproduce the comparison

To use the original binaries and inputs, download the [CLI](https://github.com/EmpyEmpt/sokol-ocr/releases/download/v0.1.0/Sokol-OCR-macOS-world.zip) and [96 frozen inputs](https://github.com/EmpyEmpt/sokol-ocr/releases/download/v0.1.0/Sokol-AppKit-96.zip) from the same release. Extract both archives in the same folder and set `release` to that folder. From the repository root, run

```sh
dist="$release/Sokol-OCR-world"
work="$release/AppKit-96"
(cd "$work/generated" && shasum -a 256 -c ../freeze.sha256)
python3 -I benchmarks/appkit/compare.py "$dist" --fresh "$work/generated" -o "$work/appkit-96.json"
```

See the [input protocol](METHOD.md) for all 2,172 labels, geometry and font behavior. The [example PNG](../../examples/commands.png) is `all24-08.png`.

### Build and render locally

Build the V4 distribution once. If you already built V4, reuse its directory as `dist`. Each report needs a new filename.

```sh
dist="$(python3 -I tools/build-best.py --v4)"
work="$(mktemp -d)"
python3 -I benchmarks/appkit/compare.py "$dist" -o "$work/appkit-12.json"
```

The default run reads seven [AppKit fixtures](../../examples/fixtures/) with 139 labels and five [reserved scenes](../../examples/reserved/) with 99. These previously seen examples include English, Russian, code, shortcuts, charts and map labels. The report separates `fixtures`, `reserved` and pooled `all`.

For the larger comparison, [render 96 synthetic screens](generate.swift) and freeze all inputs before running any reader. If you already have the original PNGs, manifests and hash list, reuse them and run only the last command.

```sh
swift benchmarks/appkit/generate.swift "$work/generated"
(cd "$work/generated" && LC_ALL=C shasum -a 256 ./*.png labels.jsonl screens.jsonl > ../freeze.sha256)
python3 -I benchmarks/appkit/compare.py "$dist" --fresh "$work/generated" -o "$work/appkit-96.json"
```

The larger set has 24 screens in each group. `en` and `ru` cover English and Russian separately, `mixed` combines them in the same window and `all24` puts all 24 languages on each screen. The report includes all four groups and their pooled totals. The generator draws offscreen with local fonts, so OS versions and installed fonts can change the pixels and reference rectangles. Check `rgba_sha256` for the renderer’s original pixel buffers and `png` for the encoded files. The runner checks the hash list before reading, sorts images by their PNG digest and copies the original bytes to numeric paths. Use `--freeze path/to/freeze.sha256` to supply a hash list elsewhere. A new local freeze records your own inputs. It cannot establish that they match an earlier Mac.

Both reports include first-read transcripts and boxes, per-request timings, model and image hashes, OS build, chip, RAM and tool versions. A run covers only these synthetic layouts. Repeated reads increase the timing sample without adding independent screens.

## Readers

Use `readers.sokol.summary.all` for standard V4 screen mode. Compare its accuracy and timing with both Vision levels. The other Sokol profiles show the effect of compute policy and row width. All five configurations are fixed before reading any image.

| Report key | Configuration |
| --- | --- |
| `sokol` | V4 screen reader, Core ML all compute units |
| `sokol-cpu` | Same reader, Core ML CPU only |
| `sokol-rows` | Core ML all, with the packaged four-width `FastRows.mlpackage` |
| `vision-fast` | Vision revision 3, Fast |
| `vision-accurate` | Vision revision 3, Accurate |

All three Sokol processes use `--angles --stream --world-packs SokolPacks` with the V4 8K CJK pack. The CPU row uses `--device coreml-cpu` to retain the same language packs. The FastRows arm pins `rows-coreml` even if the build chose a different profile for `sokol-stream`. Core ML chooses the actual processor for each operation within its allowed set.

Both Vision modes set `automaticallyDetectsLanguage` and `usesLanguageCorrection` to true, with `minimumTextHeight` zero, no custom words and the system language list at its default. Each returns its top candidate and observation rectangle. Apple describes [automatic detection](https://developer.apple.com/documentation/vision/vnrecognizetextrequest/automaticallydetectslanguage) as an attempt. Vision may ignore language options. Check each reader’s `supported` list for the [language identifiers](https://developer.apple.com/documentation/vision/vnrecognizetextrequest/supportedrecognitionlanguages%28%29) its configuration advertises. In the original Mac run Fast advertised only English, French, Italian, German, Spanish and Portuguese. All reference labels count regardless of support. Use `en` for an English-only comparison.

## Reading the report

**Exact recall** measures text and location together on the first read of each image. Match one returned line to one reference box at intersection over union ≥ 0.50, maximizing pair count and then total overlap using geometry alone. Exact text must match after Unicode NFC normalization, including case, spacing and punctuation. Recall divides exact matches by all labels. Precision divides them by all predictions. Extras count unpaired predictions. The 12-screen layout rectangles can differ from tight ink bounds. The 96-screen generator measures visible glyph bounds. A merged line or split label can lose credit even when the words are legible. The larger report also groups label, matched and exact counts by reference language. Those counts describe transcription at a location, without evaluating language identification.

**Token F1** is an additional text-only score for the 96-screen run. It ignores order and position. Within each screen, count every occurrence of each token in the references and predictions. The smaller of the two counts contributes matches. Pool these counts across the group, then divide twice the matches by the total number of reference and predicted tokens. A repeated word on a different screen cannot fill a miss.

- Normalize to NFC and preserve case. Spaces and line boundaries separate tokens without scoring as tokens themselves. Punctuation and symbols each count separately.
- Group consecutive letters and numbers. Count Han ideographs, kana, Hangul and Thai character by character, keeping combining marks with the preceding character. The code uses Unicode character names and records the Unicode database version.
- Joining two labels with a space can preserve the entire token score. Dropping a word boundary can still cost credit. A scrambled page with all the right tokens can score perfectly, so read F1 alongside exact recall.

**Warm latency** measures one request at a time across five resident processes. Each reads all full-resolution PNGs once for quality and warm-up. Ten more passes give 120 or 960 timed requests per reader. For each image the order rotates across five passes, then reverses and rotates again. Each reader occupies every position twice. Each request contains only an ID, numeric path and reset flag. No crops, language hints, reference text, retries or incremental updates enter a request. A reader error stops the run.

The timer starts before writing the prepared request and stops after Python parses the complete JSON reply. It includes file access, PNG decode, OCR, serialization and IPC. Sokol also returns word boxes and language tags. Startup, the first pass, scoring and reporting are excluded. All warm observations contribute to the median and nearest-rank p95. `launch_ms` separately includes process launch through the first reply. Caches may already be warm.

**Paired timing** divides the other reader’s warm median by this reader’s warm median per image, then takes the median across images. For instance, `readers.sokol.summary.all.median_paired_other_over_this.vision-accurate` gives the typical Vision Accurate time relative to Sokol. Compare exact counts, extras and `changed` alongside the ratio. A change means a warm reply differed in ordered line text or geometry from the first read.

The runner aborts the entire comparison if a single request takes longer than 60 seconds. It reports the reader, request and image index. Restart the full run after addressing a stall. A partial set of replies cannot be scored as a completed comparison.
