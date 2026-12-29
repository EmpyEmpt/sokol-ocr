import Foundation
import ImageIO
import SokolOCR

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

let usage = """
sokol-demo IMAGE [--device DEVICE] [--world-packs DIR] [--angles] [--json]
Devices include auto, cpu, metal, coreml, coreml-cpu, coreml-gpu and coreml-neural.
Language packs require macOS 13 or later with auto or a Core ML device.
"""
var args = CommandLine.arguments.dropFirst()
var imagePath: String?
var packs: URL?
var backend = OCRBackend.automatic
var recognition: OCROptions = []
var json = false
var positional = false
while let arg = args.popFirst() {
    switch positional ? "" : arg {
    case "--":
        positional = true
    case "-h", "--help":
        print(usage)
        exit(0)
    case "--angles":
        recognition.insert(.angles)
    case "--json":
        json = true
    case "--device":
        guard let value = args.popFirst(), let device = OCRBackend(rawValue: value) else { fail(usage) }
        backend = device
    case "--world-packs":
        guard let path = args.popFirst(), !path.isEmpty, !path.hasPrefix("--") else { fail(usage) }
        packs = URL(fileURLWithPath: path, isDirectory: true)
    default:
        guard imagePath == nil, positional || !arg.hasPrefix("-") else { fail(usage) }
        imagePath = arg
    }
}
guard let imagePath else { fail(usage) }
let url = URL(fileURLWithPath: imagePath)
guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
    let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
    let width = properties[kCGImagePropertyPixelWidth] as? Int,
    let height = properties[kCGImagePropertyPixelHeight] as? Int
else { fail("Cannot open image at \(url.path)") }

guard (1...65535).contains(width), (1...65535).contains(height), width * height <= 64 * 1024 * 1024
else { fail(OCRError.invalidSize(width: width, height: height).localizedDescription) }

// Apply file orientation before handing the full-resolution bitmap to the reader.
let options: [CFString: Any] = [
    kCGImageSourceCreateThumbnailFromImageAlways: true,
    kCGImageSourceCreateThumbnailWithTransform: true,
    kCGImageSourceThumbnailMaxPixelSize: max(width, height),
]
guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
    fail("Cannot decode image at \(url.path)")
}

do {
    let reader: OCRReader
    if let packs {
        guard #available(macOS 13.0, *) else { fail("Language packs require macOS 13 or later.") }
        reader = OCRReader(backend: backend, languagePacks: packs)
    } else {
        reader = OCRReader(backend: backend)
    }
    let result = try await reader.recognize(image, options: recognition)
    if json {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        print(String(decoding: try encoder.encode(result), as: UTF8.self))
    } else {
        print("\(result.width)×\(result.height) [\(result.backend.rawValue)]")
        print(result.text)
    }
} catch {
    fail(error.localizedDescription)
}
