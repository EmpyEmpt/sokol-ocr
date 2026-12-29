# Reserved AppKit scenes

These five original screens and their [99 labels](reference.tsv) were created independently of training. They have since been used to investigate errors and improve recognition. Treat them as development examples.

| Image | Content | Labels |
| --- | --- | ---: |
| [01](01.png) | Russian menu on a desktop, key equivalents | 20 |
| [02](02.png) | Swift editor, line numbers and Cyrillic comment | 19 |
| [03](03.png) | Photo adjustments, histogram and high-detail background | 20 |
| [04](04.png) | Energy chart, small values and units | 20 |
| [05](05.png) | Route planner, angled street names and small labels | 20 |

The reference contains one row per drawn string, including repeated text at different positions. Coordinates are pixels from the top left. The chart and map deliberately include labels that are difficult for a horizontal reader. Keep them in the denominator.

Use the bundled pixels for comparisons between Macs. To draw the scenes again with the current system fonts, run `swift tools/render_challenge.swift path-to-a-new-directory` from the repository root. Rendering does not open a window or read the desktop.

[Measurement protocol](../../benchmarks/appkit/) · [Development screens](../fixtures/README.md)
