// Full-image reference for the benchmark. No language, layout or crop hints.
import Foundation
import ImageIO
import Vision

let mode = CommandLine.arguments[1]
precondition(mode == "fast" || mode == "accurate")

struct Request: Decodable {
    let path: String
    let id: Int
}

struct Problem: Error {
    let message: String
}

func milliseconds(_ start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
}

func read(_ input: Request) throws -> [String: Any] {
    let started = DispatchTime.now().uptimeNanoseconds
    let file = URL(fileURLWithPath: input.path) as CFURL
    let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
    guard let source = CGImageSourceCreateWithURL(file, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, options)
    else { throw Problem(message: "Cannot decode PNG") }
    let decoded = milliseconds(started)
    let startOCR = DispatchTime.now().uptimeNanoseconds
    let request = VNRecognizeTextRequest()
    request.revision = VNRecognizeTextRequestRevision3
    request.recognitionLevel = mode == "fast" ? .fast : .accurate
    request.minimumTextHeight = 0
    request.automaticallyDetectsLanguage = true
    request.usesLanguageCorrection = true
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    let width = Double(image.width), height = Double(image.height)
    var lines: [[String: Any]] = []
    for observation in request.results ?? [] {
        guard let top = observation.topCandidates(1).first else { continue }
        let box = observation.boundingBox
        let left = min(width, max(0, box.minX * width))
        let upper = min(height, max(0, (1 - box.maxY) * height))
        let rect = [
            "x": left, "y": upper,
            "width": max(0, min(width, box.maxX * width) - left),
            "height": max(0, min(height, (1 - box.minY) * height) - upper)
        ]
        lines.append(["text": top.string, "confidence": top.confidence, "rect": rect])
    }
    let ocr = milliseconds(startOCR)
    var result: [String: Any] = [
        "id": input.id, "width": image.width, "height": image.height,
        "backend": "vision-" + mode, "model_step": String(request.revision), "lines": lines,
        "timing": ["read_ms": decoded, "runs_ms": [ocr], "total_ms": milliseconds(started)] as [String: Any]
    ]
    if input.id == 0 { result["supported"] = try request.supportedRecognitionLanguages() }
    return result
}

while let line = readLine() {
    try autoreleasepool {
        let input = try JSONDecoder().decode(Request.self, from: Data(line.utf8))
        let result: [String: Any]
        do {
            result = try read(input)
        } catch {
            result = ["id": input.id, "error": String(describing: error)]
        }
        let encoded = try JSONSerialization.data(withJSONObject: result)
        FileHandle.standardOutput.write(encoded + Data([10]))
    }
}
