# Public document benchmarks on Apple M4

**Vision Accurate read more text correctly. Sokol V4 page mode returned results sooner on 639 of 640 CC-OCR V2 images.** Vision took 4.47× as long at the median of matched image pairs. Vision led recognition by 17.65 percentage points on that task.

These archived measurements predate the graphics fixes in Sokol 0.1.0. They describe the earlier V4 build. For a Mac workflow that depends on a faithful transcript, consider the cost of corrections alongside response time. The three tasks here measure document text. They say little about finding a button on a screen.

## Recognition

Each percentage uses the benchmark’s own metric. Higher is better within a row. Both readers received the original pixels via numeric filenames without language, location or reference hints. Only the first response counted. Errors became empty text.

| Task | Inputs | Metric | Sokol V4 page | Vision Accurate |
| --- | ---: | --- | ---: | ---: |
| [CC-OCR V2 multilingual](cc-ocr-v2.csv) | 640 | Mean group token F1 | 71.47% | 89.12% |
| [MDPBench digital originals](documents.csv) | 680 | Page text similarity | 76.89% (662 pages) | 81.73% (661 pages) |
| [MORE paragraphs](documents.csv) | 8,221 | Crop text similarity | 76.70% | 88.99% |

**CC-OCR V2.** Vision led all 32 groups of 20 images. Sokol returned seven blanks and Vision returned none. This previously evaluated track covers 16 of Sokol’s 24 target languages. The scorer matches lowercase token multisets within each image, using non-space characters if the reference contains Han text and whitespace-delimited tokens otherwise. It pools matches and token counts within a group, then averages group F1 values equally. Word order and box placement carry no credit.

**MDPBench.** The public text component covers 17 groups of 40 digital pages, excluding photographed variants, table structure and formula rendering. The upstream matcher and page identifier rules retain different sets of pages by reader. On the 660 pages scored for both, Vision led by 4.79 percentage points on average. Sokol rejected eight oversized inputs. Vision timed out twice. The reported means each use the pages the scorer retained.

**MORE.** The same document profile processed all supplied paragraph crops from 944 pages. Similarity is one minus mean normalized edit distance, with the longer text length as denominator per crop. The upstream cleanup can remove punctuation, spaces and combining marks. Sokol returned 697 blanks. Vision returned 258, including one timeout. MORE and MDPBench each allowed 90 seconds per request.

## Latency

A separate run measured the same 640 CC-OCR V2 images on an Apple M4 with 16 GiB RAM and macOS 27.2.1 (26B131). Each resident reader processed the same order once, after one excluded warm-up. The table follows execution order.

| Reader | Median | p95 | Transcripts identical to recognition run |
| --- | ---: | ---: | ---: |
| Sokol V4 page | 44.92 ms | 124.62 ms | 640/640 |
| Sokol V4 screen | 25.56 ms | 48.33 ms | No matching quality run |
| Vision Accurate | 178.54 ms | 389.43 ms | 633/640 |

Timing starts before writing a prepared request and ends after parsing the complete JSON reply. It includes file I/O, decoding, OCR, serialization and IPC. Sokol returned geometry, language tags and profiling data alongside text. Vision returned text and timing. All calls completed. Two Vision requests exceeded 13 seconds and remain in the distribution.

The paired ratio divides Vision time by Sokol **page** time for each image before taking the median. The p95 uses linear interpolation. Fixed process order, warm caches, different response sizes and one observation per image limit what these timings show about other machines or repeated use.

## Source data and calculation

From the repository root, recompute both tables with Python 3.9+ using only the standard library.

```sh
python3 -I evaluation/summarize.py
```

[Source records](sources.json) identify the Hugging Face dataset revisions, GitHub scorer commits, model digests and reader settings. The datasets are `Eioss/CC-OCR-V2`, `Delores-Lin/MDPBench` and `zimoqingfeng/MORE`. The [summary script](summarize.py) uses [group token counts](cc-ocr-v2.csv), [document means weighted by scored counts](documents.csv) and [paired wall times in nanoseconds](paired-times.csv). MORE groups smaller than ten crops are pooled under `other`. Each timing row contains one image’s three measurements. Rows are sorted by Sokol page duration. This archive supports recalculating aggregates. It excludes images, labels, transcripts and individual recognition scores.

Sokol used Core ML, automatic orientation and independent stream requests. The page profile used the 16K CJK pack, document reader, mixed line detector, straightening and selective rereading. The screen timing used the 8K pack and standard layout detection. Vision used recognition revision 3, Accurate mode, automatic language detection and correction, default language priorities, zero minimum text height and each observation’s top candidate.
