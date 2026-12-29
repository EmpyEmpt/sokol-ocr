import CoreGraphics

/// A full image in reading order. Width, height and all rectangles use image
/// pixels with a top-left origin and exclusive right and bottom edges.
public struct OCRResult: Codable, Sendable {
    public let width: Int
    public let height: Int
    public let backend: OCRBackend
    /// Whether angle search ran. Older serialized results omit this field and language tags.
    public let angles: Bool?
    /// ISO 639-1, "und" for insufficient evidence or "mul" for mixed text.
    public let language: String?
    /// ISO 15924 script code.
    public let script: String?
    /// Relative evidence strength from zero to one.
    public let languageConfidence: Float?
    public let languageAmbiguous: Bool?
    public let lines: [Line]
    public let update: Update?

    public var text: String { lines.map(\.text).joined(separator: "\n") }

    public struct Line: Codable, Sendable {
        public let text: String
        public let confidence: Float
        public let weakest: Float
        /// Same tag format as the page, using neighboring text for context.
        public let language: String?
        public let script: String?
        public let languageConfidence: Float?
        public let languageAmbiguous: Bool?
        public let words: [Word]
        private let rect: PixelRect
        public var bounds: CGRect { rect.bounds }
    }

    public struct Word: Codable, Sendable {
        public let text: String
        public let confidence: Float
        private let rect: PixelRect
        /// Projected horizontal span within the line, using its ink height.
        public var bounds: CGRect { rect.bounds }
    }

    /// Present only on incremental reads. An unchanged frame skips inference.
    public struct Update: Codable, Sendable {
        public let unchanged: Bool
        public let full: Bool
        public let changedPixels: Int
        public let readPixels: Int
        public let regions: Int
        public let reusedLines: Int
    }
}

private struct PixelRect: Codable, Sendable {
    let x, y, width, height: Int
    var bounds: CGRect { CGRect(x: x, y: y, width: width, height: height) }
}
