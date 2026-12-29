# Fresh AppKit inputs

Generate into a fresh directory on macOS using the system Swift toolchain.

```sh
swift generate.swift generated
(cd generated && shasum -a 256 -c ../freeze.sha256)
```

The reference render used macOS 27.2.1 (26B131), arm64, Apple Swift 6.4 and system fonts. Font fallback, rasterization, JSON serialization and PNG encoding can vary across releases. The freeze records SHA-256 for the 96 PNG files and both manifests relative to the output directory. Each screen also has a raw pixel digest for comparisons independent of PNG encoding.

These are synthetic crops of fictional Mac tools. All copy and vector controls were authored for this set. AppKit supplies fonts, Core Text shapes the strings, and Core Graphics paints offscreen. The process uses no desktop, user data, screenshots, OCR engine or prior ground truth.

Each of four groups has 24 images, six per layout (settings, table, activity, palette). Each group has six images in each combination of light/dark and 1x/2x. The English and Russian sets use corresponding workspaces. Mixed screens combine English and Russian across interface elements. On each all24 screen, one command appears in all 24 languages, with English interface controls. The 24 commands and the language positions change between screens. Corresponding layouts and repeated controls make these related examples. They do not measure performance on independent real applications.

- `labels.jsonl` contains one UTF-8 object per rendered label. Each table cell, button or complete log line is one element. `text` is the exact source in logical Unicode order, including for Arabic and Hebrew. `lang` is the intended ISO 639-1 language. The log message determines the language of paths with file extensions. Each `x,y,w,h` rectangle is the tight nonzero-alpha extent of a separately rendered text layer before compositing, in physical pixels from the top left. Right and bottom edges are exclusive. Row order is paint order, with no reading-order requirement.
- `screens.jsonl` contains one object per image, joined by `file`. Width and height are physical pixels. `rgba_sha256` hashes top-to-bottom, left-to-right sRGB RGBA8 bytes with opaque alpha and no row padding.
