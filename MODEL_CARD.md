# Sokol OCR model card

**24 languages on macOS · Offline inference · [MIT code and weights](LICENSE)**

Sokol reads interface labels, code, and printed pages. The V4 Mac package combines the embedded **step 311500** screen reader with specialist models for eight more languages and a separate document pipeline. The CLI returns text, line and word boxes, confidence scores, and language estimates. Coordinates are pixels from the top left of the original image.

[Benchmark report](REPORT.md) · [Build guide](docs/build-best.md) · [Training sources and licenses](THIRD_PARTY.md)

## Choose a reader

Build V4 from the repository root and read a [sample screenshot](examples/fixtures/editor-2x.png).

```sh
dist="$(python3 -I tools/build-best.py --v4)"
"$dist/sokol" examples/fixtures/editor-2x.png --device coreml --angles --json
```

| Input | What runs |
| --- | --- |
| Multilingual screenshot | V4 uses the embedded reader and [three specialist readers](models/v4/SokolPacks/sources.json). Add `--angles` for rotated text. |
| Scan or dense page | `--page` adds a [line detector](models/v4/Document/export.json), switches to the [step 322100 document reader](models/v4/DocumentReader/coreml.json), and expands the CJK vocabulary from 8,192 to 16,384 classes. The builder combines [Wide](models/v4/Wide/) with the V4 specialists. |
| Repeated updates to one window | `--fast-rows --stream --incremental --warm` uses the same primary weights with a graph optimized for short rows. Reset the stream when changing sources. |
| Latin or Cyrillic text only | `--embedded --device cpu` runs the [embedded model](models/cpu.json) alone. |

**Native24** is the earlier 24-language screen configuration. Run `python3 -I tools/build-best.py` without `--v4` to pair step 311500 with [SokolPacks-native24](models/SokolPacks-native24/sources.json). Both multilingual configurations require Core ML. Keep the executable, `SokolBuild.json`, model folders, and notices together.

## Language coverage

| Reader | Languages |
| --- | --- |
| Embedded | English, Russian, Spanish, French, German, Portuguese, Italian, Dutch, Turkish, Polish, Ukrainian, Vietnamese, Indonesian, Czech, Swedish, Romanian |
| East Asian | Chinese, Japanese, Korean |
| Indic and Thai | Hindi, Bengali, Thai |
| Right to left | Arabic, Hebrew |

## Architecture and training

Sokol locates text lines and [normalizes each line](src/preprocess.rs) to a single channel, 32 pixels high. A [visual classifier](src/script_router.rs) selects a reader. The embedded [19-layer convolutional network](src/cpu.rs) has [1,165,152 parameters](models/training/provenance.json) and scores 448 classes, including a blank, every four horizontal pixels. For long lines, Sokol [joins scores across overlapping windows](src/long_line.rs) before [CTC decoding](src/decode.rs). A separate [language classifier](src/language.rs) uses the recognized text and layout.

Training began with [synthetic Core Text renders](models/training/provenance-v1.json). [Later stages](third-party/core/NOTICE) added multilingual UI strings, prose, code, Windows font rendering, and variations of difficult examples. Exact line matches on development screens determined the choice of the `restore` checkpoint. The [CPU](models/cpu.json) and [Core ML](models/coreml.json) manifests record the same checkpoint hash. The [V4 manifest](tools/world/v4.json) pins the companion models.

V4 specialists also learned from selected NVIDIA and TextMuSS synthetic examples. The document recognizer used [filtered ScreenParse web text crops](models/v4/DocumentReader/licenses/NOTICE). The release includes inference weights and provenance manifests. Reproducing training exactly would require the original data and the order in which shards arrived.

## Limits

- **Detection.** Small glyphs, complex backgrounds, and dense layouts can cause missed or extra lines. Check redaction boundaries against the original pixels.
- **Recognition.** Page mode uses more memory and can lose accuracy on short paragraphs. Review lookalike characters in code and identifiers.
- **Language tags.** Short labels can fit several languages. The [language confidence score](src/language.rs) measures evidence strength and has no probability calibration.
