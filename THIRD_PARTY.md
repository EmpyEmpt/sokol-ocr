# Sokol OCR credits

Sokol trained the included OCR models. The sources below contributed training material, vocabularies or software. Their original licenses and notices apply to those contributions. The project license makes no grant of rights to the underlying datasets, web pages or fonts. No endorsement is implied.

## Embedded components

Even a build without external packs includes language profiles, character tables and layout classifiers.

| Component | Sources and notices |
| --- | --- |
| CPU and Core ML recognizer, script classifiers | [Training sources and modifications](third-party/core/NOTICE), [Babel](third-party/core/BABEL_LICENSE) and [shared license texts](models/SokolPacks-native24/licenses/) |
| Language identification | [Chromium, Android and Unicode credits](models/language/NOTICE.challenger), [base inputs](models/language/inputs-challenger.json) and [context inputs](models/language/inputs-context.json). Keep all three `LICENSE.*` files in `models/language/`. |
| CJK character tables | [Han16](training/han16/NOTICE), [CJK](models/SokolPacks-native24/licenses/NOTICE-cjk) and [supplementary text](training/supplement/NOTICE) from Common Voice and Microsoft |
| Layout classifiers | [Browser render credits](training/web/NOTICE), [licenses and photo credits](training/web/licenses/) and [source list](training/web/sources.json) |
| Optional scene reader interface | [PARSeq Tiny credit](tools/scene/NOTICE) and [Apache License 2.0](tools/scene/LICENSE-APACHE-2.0) for the scene alphabet and compatibility work. The native packs contain no PARSeq or PaddleOCR weights. |

## Additional models

Keep each pack's notices, license files and source records with its weights. Paths in this table refer to the source repository.

| Model directory | Credits |
| --- | --- |
| [Native24](models/SokolPacks-native24/NOTICE) | [CJK](models/SokolPacks-native24/licenses/NOTICE-cjk), [Indic and Thai](models/SokolPacks-native24/licenses/NOTICE-indic), [Arabic and Hebrew](models/SokolPacks-native24/licenses/NOTICE-rtl) |
| [V4 specialists](models/v4/SokolPacks/NOTICE) | [Training sources](models/v4/SokolPacks/licenses/), including [NVIDIA](models/v4/SokolPacks/licenses/nvidia-NOTICE) and [TextMuSS](models/v4/SokolPacks/licenses/textmuss-NOTICE) |
| [V4 extended CJK](models/v4/Wide/NOTICE) | Adds [text and font credits](models/v4/Wide/licenses/) to the V4 specialists. Keep both sets of notices. |
| [V4 document line detector](models/v4/Document/Notices/NOTICE) | [Synthetic pages, browser layouts and NVIDIA data](models/v4/Document/Notices/) |
| [V4 document recognizer](models/v4/DocumentReader/licenses/NOTICE) | [ScreenParse and synthetic training sources](models/v4/DocumentReader/licenses/) |

Sokol selected and cropped training examples, normalized text or image data and converted annotations for these datasets.

- [NVIDIA OCR Synthetic Multilingual v1](https://huggingface.co/datasets/nvidia/OCR-Synthetic-Multilingual-v1) by Ryan Chesler, NVIDIA, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The line detector used grayscale pages with adjusted line boxes. The specialist readers used selected lines.
- [TextMuSS-10M](https://huggingface.co/datasets/Yesianrohn/TextMuSS-10M) by Xingsong Ye and coauthors, [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Sokol filtered and augmented synthetic lines. See the [full author credit](models/v4/SokolPacks/licenses/textmuss-NOTICE).
- [ScreenParse](https://huggingface.co/datasets/docling-project/screenparse) by A. Said Gurbuz, Sunghwan Hong, Ahmed Nassar, Marc Pollefeys and Peter Staar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The document recognizer used filtered text crops from web pages. Individual sites and their contributors may hold separate rights. The release excludes the pages, transcripts and training crops.

## Redistributing binaries

Keep the project license and the notices for the components you distribute. The macOS packaging tools collect Rust dependency credits in `Notices/Cargo.txt`, standard library notices in `Notices/`, and model credits in `Notices/` and alongside the additional models. Retain the entire notices directory when copying a packaged binary. For a custom build, collect license texts and attribution for the dependencies linked into that build.
