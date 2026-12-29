# Sokol OCR 0.1.0 · Mac benchmark report

**A fast local reader for user interfaces.** On an Apple M4, Sokol returned text and coordinates sooner than Vision Accurate on all 96 synthetic Mac windows by per-image median. It recovered 195 more exact labels and produced 103 more unpaired lines. When a job depends on the transcript of a scanned document, Vision Accurate has the stronger results here.

[Reproduce](benchmarks/appkit/) · [Raw timings and line boxes](benchmarks/appkit/results/screens-96.json) · [Large screen sets](benchmarks/scale/) · [Public documents](evaluation/) · [Model card](MODEL_CARD.md)

## A screenshot to a usable result

Apple M4, 16 GiB, macOS 27.2.1 (26B131). The [release binary](https://github.com/EmpyEmpt/sokol-ocr/releases/tag/v0.1.0) is universal. Measurements used the arm64 slice. **V4** names the reader configuration, **0.1.0** the software release.

The [renderer](benchmarks/appkit/generate.swift) created 96 fictional windows with 2,172 reference labels. We fixed the inputs and reader configurations before collecting outputs. Each group has 24 images, evenly split across 1× and 2×, light and dark. They range from 586 × 398 to 1950 × 1128 pixels. Layouts and controls repeat. This measures a particular kind of UI, and cannot establish a ranking across real apps, other hardware or OCR in general.

| Reader | Exact / labels | Precision | Extra lines | Token F1 | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sokol V4** | **2,020 / 2,172** | **87.03%** | 151 | **99.88%** | **4.68 ms** | **6.70 ms** |
| Sokol V4, four-width graph | 2,020 / 2,172 | 87.03% | 151 | 99.88% | 4.34 ms | 6.48 ms |
| Sokol V4, Core ML CPU only | 2,020 / 2,172 | 87.03% | 151 | 99.88% | 9.61 ms | 12.77 ms |
| Vision Accurate | 1,825 / 2,172 | 83.91% | 48 | 95.25% | 78.11 ms | 132.25 ms |
| Vision Fast | 756 / 2,172 | 38.99% | 35 | 56.28% | 30.28 ms | 45.07 ms |

- **Timing.** Each reader runs as a persistent process. A request loads a full-resolution PNG and returns parsed JSON. File access, decoding, recognition, serialization and IPC count. Launch, the initial quality pass and scoring are excluded. There are ten more passes with rotating order, 960 warm observations per reader. No frame reuse, language hints or reference crops. Median per-image Vision Accurate time divided by Sokol time was **16.40×** across the 96 pairs.
- **Exact labels.** Pair lines and reference rectangles one-to-one by geometry alone, with intersection over union of at least 0.50. Text must match after NFC normalization, including case, spacing and punctuation. Recall divides hits by reference labels. Precision divides by returned lines. Extras are unpaired predictions.
- **Token F1.** Count matching tokens within each screen, including punctuation and repeated words, ignoring order and location. The [tokenizer](benchmarks/appkit/compare.py) treats several scripts character by character. This measures how much text survives even if line boundaries change. A high score alone does not establish reading order or reliable click targets.

The first candidate also ran on these fixed inputs. We revised graphics handling after a separate review of the larger screen sets, then reran every reader. One comparison stalled inside Vision Accurate and was stopped. The published run completed all requests. The [runner](benchmarks/appkit/compare.py) now aborts a comparison after a 60-second request timeout. These numbers describe a complete run and do not estimate stall frequency.

### Which windows worked?

| Screens | Sokol exact | Vision Accurate exact | Sokol median | Vision Accurate median |
| --- | ---: | ---: | ---: | ---: |
| English | 438 / 492 | 407 / 492 | 4.43 ms | 69.65 ms |
| Russian | 444 / 492 | **464 / 492** | 4.66 ms | 68.95 ms |
| English and Russian together | 443 / 492 | 439 / 492 | 4.63 ms | 69.28 ms |
| All 24 languages together | **695 / 696** | 515 / 696 | 5.42 ms | 105.06 ms |

The last group shows one command translated into 24 languages with English controls. Across all layouts, Sokol matched 444/444 settings labels, 874/876 table cells and controls, 439/444 command palette labels and **263/408 activity log labels**. The logs account for 147 of 151 extra lines. The renderer treats a timestamp and its message as one element. Sokol often returned them separately. An agent looking for a complete log entry may have to join adjacent boxes.

**Language identification is a separate task.** Sokol correctly tagged 2,151 of 2,170 matched boxes. Requiring location, exact text and language together gave 2,001/2,172 overall and 677/696 on the all-language screens. Two repeated English controls caused 12 of 19 tag errors. Short captions and translations shared by multiple languages are ambiguous. [Per-language results](benchmarks/appkit/LANGUAGES.md)

### Reader choices matter

The [Vision adapter](benchmarks/appkit/vision.swift) requests revision 3 with language correction, [automatic detection](https://developer.apple.com/documentation/vision/vnrecognizetextrequest/automaticallydetectslanguage) and a zero minimum text height. On this Mac Fast reported just six [supported languages](https://developer.apple.com/documentation/vision/vnrecognizetextrequest/supportedrecognitionlanguages%28%29). Accurate reported 33 language identifiers. The full table includes every reference even when unsupported.

For an English-only comparison, we also ran [Tesseract 5.5.6](benchmarks/appkit/TESSERACT.md) with its English model specified in advance. The same 24 images and matching code were used in a separate timing session.

| Reader on English | Exact / 492 | Token F1 | Median |
| --- | ---: | ---: | ---: |
| Sokol V4 | 438 | 99.77% | 4.43 ms |
| Vision Accurate | 407 | 95.75% | 69.65 ms |
| Vision Fast | 340 | 85.57% | 26.34 ms |
| Tesseract automatic (PSM 3) | 327 | 91.77% | 58.92 ms |
| Tesseract sparse (PSM 11) | 356 | 88.47% | 57.46 ms |

Other projects report different workloads. For example, [PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv6/PP-OCRv6.en.md) publishes M4 timings on a mix of scenes and documents. Those figures cannot establish a speed ratio on these screenshots.

## First use and memory

A new process can be much slower. In the 96-screen comparison the standard Sokol process took **62 ms** from launch through its first response. The four-width graph took 48 ms. A model cache may already exist. For repeated reads, keep a process open. For a single screenshot, Auto can begin with a CPU path while the accelerator prepares.

A separate replay used one 1152 × 768 image with 74 lines and all 24 languages. A previous build took 9,450 ms internally. The release took **172 ms** in Auto with an empty Sokol cache. In a separate fresh cache, `sokol-prewarm` took 1.20 s and the following explicit Core ML process reported 73 ms. Both new reads returned the same text. These are single observations, with different system cache states and load. This comparison illustrates startup costs, without isolating the effect of any one change.

For a separate memory reading we streamed the 96 PNGs once in the same order, resetting each request, with `/usr/bin/time -lp`. Peak process RSS was **45.52 MiB** and the reported peak memory footprint was **31.50 MiB**. Neither figure measures the entire OS or all accelerator allocations. [Startup and memory data](benchmarks/appkit/results/startup-memory.json)

## Harder screens and documents

The [large screen evaluation](benchmarks/scale/) compares the release to a previous V4 build. The same 26,640 images were used in earlier development. The public data contains aggregate counts and hashes. Use the separate AppKit kit for a locally reproducible comparison.

| Known synthetic screens | Images | Exact lines | Precision | Box + language |
| --- | ---: | ---: | ---: | ---: |
| Main, 1,000 per locale | 24,000 | 97.95% | 97.59% | 99.09% |
| Crowded, 15 languages at once | 1,000 | 91.98% | 92.96% | 92.46% |
| Crowded, 24 languages at once | 1,000 | 91.33% | 92.65% | 91.33% |
| V4 confirmation, 24 languages | 576 | 88.91% | 73.16% | 90.47% |

Box + language includes missing detections in its denominator. It checks eligible monolingual labels containing letters. See [per-language counts](benchmarks/scale/languages.csv) and [source locales](benchmarks/scale/locales.csv). On the main set, English-locale screens scored 98.81% exact and Russian-locale screens scored 98.13%. All 24 groups include mixed examples.

Compared with the preceding V4 build, the release recovered 114 exact lines and lost four on the main set. There were 49 additional unmatched predictions. **Illustrations are a failure case.** On 64 text-free controls, both builds returned 324 false lines across 25 illustrated screens.

The [12 development fixtures](benchmarks/appkit/results/development-12.json) are useful for inspecting specific UI bugs. The release matched 231/238 labels there. They informed the graphics fixes, so they are excluded from the 96-screen comparison.

Public document results come from the [earlier V4 page pipeline](evaluation/), before the 0.1.0 graphics fixes. Each row has its own scoring rule. Higher is better within a row.

| Public task | Input | Sokol V4 | Vision Accurate |
| --- | --- | ---: | ---: |
| CC-OCR V2 multilingual | 640 images, mean group F1 | 71.47% | **89.12%** |
| MDPBench digital originals | 680 pages, text similarity | 76.89% | **81.73%** |
| MORE | 8,221 paragraphs, text similarity | 76.70% | **88.99%** |

On the 640 CC-OCR V2 images the page reader finished sooner on 639, with a median paired ratio of 4.47×. Vision produced better transcripts in all 32 groups. MDPBench retained 662 Sokol and 661 Vision pages. See the [archived protocol and data](evaluation/) for denominators and timeouts.

**Practical choice.** Use the screen reader when response time and text location both matter. For documents, compare the cost of corrections on your own pages. For unattended actions, check the matched words and surrounding pixels before trusting a coordinate.
