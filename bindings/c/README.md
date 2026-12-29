# Sokol OCR for C, C++ and Objective-C

Use [SokolC.h](include/SokolC.h) to recognize top-down RGBA8 pixels on a worker queue. The library returns UTF-8 JSON with line text, word positions, confidence and language tags. The embedded CPU reader covers 16 languages on macOS 12+. Core ML and the 24-language packs require macOS 13+.

## Read an image

From `bindings/c` in the source checkout, use Rust 1.95+ and the Xcode command line tools. The [ImageIO example](examples/read-image.c) accepts an upright PNG.

```sh
MACOSX_DEPLOYMENT_TARGET=12.0 cargo build --release --locked
clang -mmacosx-version-min=12.0 -Iinclude examples/read-image.c target/release/libsokol_c.a \
  -framework Foundation -framework CoreML -framework CoreVideo -framework Accelerate \
  -framework Metal -licucore -framework CoreGraphics -framework ImageIO -o read-image
./read-image ../../examples/fixtures/menu-2x.png
./read-image ../../tools/world/prewarm.png ../../models/v4/SokolPacks
```

The first command runs OCR on CPU. The second enables Core ML, language routing and angle search. For a prebuilt package, skip Cargo and replace `target/release/libsokol_c.a` with `./libsokol_c.a`. Supply your own PNG and, if packaged, `./SokolPacks`.

## Use the API

Create one engine per ordered stream and reuse it. This example handles a single frame and releases its resources.

```c
#include <SokolC.h>
#include <stdio.h>

void read_frame(const uint8_t *pixels, size_t length, uint32_t width,
                uint32_t height, size_t stride) {
    char *error = NULL;
    SokolEngine *engine = sokol_v1_create(SOKOL_BACKEND_AUTO, &error);
    if (engine) {
        char *json = sokol_v1_recognize(engine, pixels, length, width, height,
                                       stride, 0, &error);
        if (json) puts(json);
        sokol_v1_free(json);
        sokol_v1_destroy(engine);
    }
    if (error) fprintf(stderr, "%s\n", error);
    sokol_v1_free(error);
}
```

The call borrows the pixels. Stride is in bytes and may include padding. Free each returned string exactly once. Wait for in-flight calls before destroying an engine. An empty `lines` array is a successful read.

For 24 languages, call `sokol_v1_create_with_packs(SOKOL_BACKEND_COREML, directory, &error)` with a trusted UTF-8 directory path. Choose `SOKOL_BACKEND_COREML_CPU` for CPU-only inference with packs. The extra readers load on demand, so keep the full directory available for the engine's lifetime.

| Flag | When to use it |
| --- | --- |
| `SOKOL_FLAG_LINE` | One tightly cropped horizontal line |
| `SOKOL_FLAG_LITERAL` | Preserve the model's spelling |
| `SOKOL_FLAG_ANGLES` | Rotated or stepped labels in a full image. Incompatible with line and incremental modes |
| `SOKOL_FLAG_INCREMENTAL` | Consecutive frames from one source. Call `sokol_v1_reset` before changing the source or crop origin to release cached pixels and text |

Coordinates use original image pixels from the top left. Right and bottom edges are exclusive. Word bounds and language confidence are estimates.

## Distribute a universal library

From `bindings/c`, use Python 3.9+ and both Rust targets. Choose a new output directory.

```sh
rustup component add rust-docs
rustup target add aarch64-apple-darwin x86_64-apple-darwin
SOKOL_PACKS_DIR=../../models/v4/SokolPacks ./build.sh ../../build/SokolC
```

Omit `SOKOL_PACKS_DIR` for the embedded reader alone. The folder contains the static library, public headers, example, model receipt and notices. Keep `Notices/` and any `SokolPacks/` with the distribution, including their license files.
