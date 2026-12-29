# Sokol OCR for Swift

`OCRReader` is a reusable actor that recognizes a `CGImage` or RGBA8 buffer offline. The embedded CPU reader covers 16 languages on macOS 12+. Core ML and the optional 24-language packs require macOS 13+.

## Run the demo

From `bindings/swift` in the source checkout, use Xcode with Swift 5.9+, Python 3.9+ and Rust 1.95+. Build the universal XCFramework before opening the package in Xcode.

```sh
rustup component add rust-docs
rustup target add aarch64-apple-darwin x86_64-apple-darwin
./build.sh
swift run -c release sokol-demo ../../examples/fixtures/menu-2x.png --device cpu
swift run -c release sokol-demo ../../tools/world/prewarm.png \
  --world-packs ../../models/v4/SokolPacks --device coreml --angles --json
```

If the folder already contains `SokolC.xcframework`, skip the Rust and build steps. Use `swift run -c release sokol-demo /path/to/image.png` with your own image. For a package with extra readers, add `--world-packs ./SokolPacks --device coreml`.

## Use in an app

In Xcode, add this folder as a local package and link the `SokolOCR` library. Reuse the actor across requests. It loads the model on the first read or `try await reader.warmUp()`.

```swift
import CoreGraphics
import SokolOCR

let reader = OCRReader()

func read(_ image: CGImage) async throws {
    let result = try await reader.recognize(image)
    print(result.backend, result.text)
    for line in result.lines {
        print(line.text, line.bounds, line.language ?? "und")
    }
}
```

Pass an upright image. The demo applies file orientation with ImageIO. For top-down RGBA8 in a `Data` buffer, use `try await reader.recognize(rgba: bytes, width: w, height: h, bytesPerRow: stride)`. Row padding is allowed.

- Results use original image pixels from the top left. Word bounds are estimates. An empty `lines` array means no text was recognized. Errors throw `OCRError`.
- Use `.singleLine` for one horizontal crop or `.literal` to preserve the model's spelling. Use `.angles` for rotated and stepped labels on full images. It cannot be combined with `.singleLine` or `.incremental`.
- For consecutive frames, await each `reader.recognize(image, options: [.incremental])` in order. The reader retains the previous frame and text. Call `try await reader.reset()` before switching windows or crop origins.

## Add eight languages

The packs add Chinese, Japanese, Korean, Arabic, Hebrew, Hindi, Bengali and Thai. Copy the complete `SokolPacks` directory into your app's resources before signing. Keep the directory available while the reader is active. The models load on demand.

```swift
import Foundation
import SokolOCR

@available(macOS 13.0, *)
func makeReader(packs: URL) -> OCRReader {
    OCRReader(backend: .coreML, languagePacks: packs)
}
```

Select `.coreMLCPU` to run all 24 languages on CPU. The standalone `.cpu` and `.metal` backends use only the embedded reader.

## Distribute a standalone Swift package

From `bindings/swift`, choose a new output directory. This builds the local XCFramework and copies the Swift package, model receipt, notices and optional readers to that folder.

```sh
SOKOL_PACKS_DIR=../../models/v4/SokolPacks ./build.sh ../../build/SokolOCR
```

Omit `SOKOL_PACKS_DIR` for the embedded reader alone. The recipient needs Swift and Xcode. Rust and Python are build-time dependencies only. Include `Notices/` and the licenses in any `SokolPacks/` directory when redistributing the library or app.
