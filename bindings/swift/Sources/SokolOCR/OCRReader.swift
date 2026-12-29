import CoreGraphics
import Foundation
import SokolC

public enum OCRBackend: String, Codable, Sendable {
    case automatic = "auto", cpu, metal
    case coreML = "coreml"
    case coreMLCPU = "coreml-cpu"
    case coreMLGPU = "coreml-gpu"
    case coreMLNeuralEngine = "coreml-neural"

    fileprivate var code: UInt32 {
        switch self {
        case .automatic: SOKOL_BACKEND_AUTO
        case .cpu: SOKOL_BACKEND_CPU
        case .metal: SOKOL_BACKEND_METAL
        case .coreML: SOKOL_BACKEND_COREML
        case .coreMLCPU: SOKOL_BACKEND_COREML_CPU
        case .coreMLGPU: SOKOL_BACKEND_COREML_GPU
        case .coreMLNeuralEngine: SOKOL_BACKEND_COREML_NEURAL
        }
    }
}

public struct OCROptions: OptionSet, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    /// The input is already cropped to a single horizontal line.
    public static let singleLine = Self(rawValue: SOKOL_FLAG_LINE)
    /// Preserve mixed-script model spelling.
    public static let literal = Self(rawValue: SOKOL_FLAG_LITERAL)
    /// Retain the last frame and reuse unchanged regions on the next read.
    public static let incremental = Self(rawValue: SOKOL_FLAG_INCREMENTAL)
    /// Search for tilted, vertical and stepped labels on a full image.
    /// Incompatible with singleLine and incremental.
    public static let angles = Self(rawValue: SOKOL_FLAG_ANGLES)
}

public enum OCRError: LocalizedError {
    case invalidSize(width: Int, height: Int)
    case invalidBuffer
    case imageConversion
    case engine(String)
    case invalidResponse(String)

    public var errorDescription: String? {
        switch self {
        case let .invalidSize(width, height):
            "Invalid image size \(width)×\(height). Use 1…65535 per axis and at most 67,108,864 pixels."
        case .invalidBuffer: "The RGBA buffer is truncated or its row stride is too small."
        case .imageConversion: "Cannot render this CGImage as an RGBA bitmap."
        case .engine(let message): message
        case .invalidResponse(let detail): "Cannot decode Sokol OCR output. \(detail)"
        }
    }
}

/// One reusable engine. Submit incremental frames sequentially from one source.
public actor OCRReader {
    private let backend: OCRBackend
    private let languagePacks: URL?
    private var engine: Engine?

    /// Loading is deferred until the first read or warm-up.
    public init(backend: OCRBackend = .automatic) {
        self.backend = backend
        self.languagePacks = nil
    }

    /// Enable additional Core ML readers from a trusted local directory.
    /// Choose automatic or a Core ML backend. Keep the directory available
    /// for the reader's lifetime, since script models load on demand.
    @available(macOS 13.0, *)
    public init(backend: OCRBackend = .automatic, languagePacks: URL) {
        self.backend = backend
        self.languagePacks = languagePacks
    }

    /// Start automatic device preparation in the background.
    public func warmUp() throws {
        let handle = try load()
        try native { sokol_v1_warm_up(handle, $0) == 0 ? () : nil }
    }

    /// Release cached pixels and text while keeping the model loaded.
    public func reset() throws {
        guard let engine else { return }
        try native { sokol_v1_reset(engine.handle, $0) == 0 ? () : nil }
    }

    /// Recognize the pixels in the image's native orientation.
    public func recognize(_ image: CGImage, options: OCROptions = []) throws -> OCRResult {
        let width = image.width, height = image.height
        try validate(width, height)
        let format = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        guard !image.isMask, let sRGB = CGColorSpace(name: CGColorSpace.sRGB),
            let context = CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8,
                bytesPerRow: width * 4, space: sRGB, bitmapInfo: format
            ),
            let pixels = context.data
        else { throw OCRError.imageConversion }

        // Quartz handles source stride and color conversion. An unflipped
        // bitmap context maps the first image row to the first memory row.
        context.setBlendMode(.copy)
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        defer { withExtendedLifetime(context) {} }
        let buffer = UnsafeRawBufferPointer(start: pixels, count: context.bytesPerRow * height)
        return try read(buffer, width, height, context.bytesPerRow, options)
    }

    /// Top-down RGBA8. Padding between rows is allowed, including for crops
    /// that end at the last visible pixel without trailing padding.
    public func recognize(
        rgba: Data, width: Int, height: Int, bytesPerRow: Int, options: OCROptions = []
    ) throws -> OCRResult {
        try validate(width, height)
        return try rgba.withUnsafeBytes { try read($0, width, height, bytesPerRow, options) }
    }

    private func validate(_ width: Int, _ height: Int) throws {
        guard (1...65535).contains(width), (1...65535).contains(height),
            width * height <= 64 * 1024 * 1024
        else { throw OCRError.invalidSize(width: width, height: height) }
    }

    private func read(
        _ buffer: UnsafeRawBufferPointer, _ width: Int, _ height: Int, _ stride: Int,
        _ options: OCROptions
    ) throws -> OCRResult {
        let row = width * 4
        guard stride >= row, buffer.count >= row, (buffer.count - row) / stride >= height - 1,
            let pixels = buffer.baseAddress?.assumingMemoryBound(to: UInt8.self)
        else { throw OCRError.invalidBuffer }

        let handle = try load()
        let response = try native {
            sokol_v1_recognize(
                handle, pixels, buffer.count, UInt32(width), UInt32(height), stride, options.rawValue, $0
            )
        }
        defer { sokol_v1_free(response) }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            return try decoder.decode(OCRResult.self, from: Data(bytes: response, count: strlen(response)))
        } catch {
            throw OCRError.invalidResponse(String(describing: error))
        }
    }

    private func load() throws -> OpaquePointer {
        if let engine { return engine.handle }
        let handle: OpaquePointer
        if let languagePacks {
            guard #available(macOS 13.0, *) else {
                throw OCRError.engine("Language packs require macOS 13 or later.")
            }
            let path = languagePacks.path
            guard languagePacks.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
                throw OCRError.engine("Use a local file URL for the language pack directory.")
            }
            handle = try path.withCString { directory in
                try native { sokol_v1_create_with_packs(backend.code, directory, $0) }
            }
        } else {
            handle = try native { sokol_v1_create(backend.code, $0) }
        }
        engine = Engine(handle)
        return handle
    }

    private final class Engine {
        let handle: OpaquePointer
        init(_ handle: OpaquePointer) { self.handle = handle }
        deinit { sokol_v1_destroy(handle) }
    }
}

private func native<T>(
    _ call: (UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> T?
) throws -> T {
    var message: UnsafeMutablePointer<CChar>?
    defer { sokol_v1_free(message) }
    guard let value = call(&message) else {
        throw OCRError.engine(message.map { String(cString: $0) } ?? "Sokol OCR failed.")
    }
    return value
}
