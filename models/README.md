# Model files

The [model card](../MODEL_CARD.md) describes the readers and their limits. For a first run, use
[`infer.py`](../infer.py) or a [Mac release](https://github.com/EmpyEmpt/sokol-ocr/releases).
The runtime pairs each graph with its own alphabet, preprocessing and decoder.

| Files | Role |
| --- | --- |
| [sokol.bin](sokol.bin) · [CPU manifest](cpu.json) | Embedded 448-class screen reader, step 311500 |
| [sokol.mlpackage](sokol.mlpackage/) · [Core ML manifest](coreml.json) | Accelerator export of the same checkpoint |
| [V4 packs](v4/SokolPacks/) | Screen readers for Chinese, Japanese, Korean, Arabic, Hebrew, Hindi, Bengali and Thai |
| [Wide](v4/Wide/) | 16,384-class replacement for the V4 CJK reader on pages |
| [Document](v4/Document/) · [DocumentReader](v4/DocumentReader/) | Page text detection and the document recognizer |
| [Language profiles](language/) | Language estimation from text and context |
| [Native24](SokolPacks-native24/) | Earlier multilingual screen readers for comparison and compatibility |

[Build V4](../docs/build-best.md) to assemble the screen and document readers. The package builder
checks the [model digests](../tools/world/v4.json). Keep the generated directories together.

[Training records](../training/) · [Source notices](../THIRD_PARTY.md) · [License](../LICENSE)
