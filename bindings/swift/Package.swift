// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SokolOCR",
    platforms: [.macOS(.v12)],
    products: [
        .library(name: "SokolOCR", targets: ["SokolOCR"]),
        .executable(name: "sokol-demo", targets: ["SokolDemo"]),
    ],
    targets: [
        .binaryTarget(name: "SokolC", path: "SokolC.xcframework"),
        .target(
            name: "SokolOCR",
            dependencies: ["SokolC"],
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("Foundation"),
                .linkedFramework("Metal"),
                .linkedLibrary("icucore"),
            ]
        ),
        .executableTarget(name: "SokolDemo", dependencies: ["SokolOCR"]),
    ]
)
