# Mac interface examples

These seven fictional AppKit windows have 139 labeled controls, shortcuts, lines and
table cells. They have been used for development and debugging. See the [benchmark
protocol](../../benchmarks/appkit/) for the separate 96-window comparison.

| Image | Labels |
| --- | --- |
| [Directory](directory-1x.png) | [Column headings, cells and a dash placeholder](directory-1x.tsv) |
| [Menu](menu-2x.png) | [Commands and keyboard shortcuts](menu-2x.tsv) |
| [Console](console-1x.png) | [Terminal output](console-1x.tsv) |
| [Editor](editor-2x.png) | [Source code](editor-2x.tsv) |
| [Preferences](preferences-1x.png) | [English import options](preferences-1x.tsv) |
| [Reader](reader-2x.png) | [Body text](reader-2x.tsv) |
| [Replace](replace-2x.png) | [Russian file conflict dialog](replace-2x.tsv) |

Each UTF-8 TSV describes text in drawing order. Coordinates start at the upper left
of the image. Rectangles enclose typographic layout bounds, so whitespace and
antialiasing can differ from tight ink bounds. Indentation is positional. Icons and
the terminal cursor are excluded.

To render the scenes on macOS, run `swift tools/render_samples.swift /tmp/sokol-samples`
from the repository root. Rendering uses local fonts and needs no desktop capture.
Keep each PNG with its own TSV when comparing Macs.
