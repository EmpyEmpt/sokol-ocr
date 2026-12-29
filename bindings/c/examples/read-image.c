#include <SokolC.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Read an upright PNG with ImageIO, hand native-size top-down sRGB pixels to Sokol. */
int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fputs("read-image INPUT.png [SokolPacks]\n", stderr);
        return 2;
    }
    CFURLRef path = CFURLCreateFromFileSystemRepresentation(NULL,
        (const UInt8 *)argv[1], strlen(argv[1]), false);
    CGImageSourceRef source = path ? CGImageSourceCreateWithURL(path, NULL) : NULL;
    if (path) CFRelease(path);
    if (!source) {
        fputs("Cannot open the image.\n", stderr);
        return 1;
    }
    CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
    CFRelease(source);
    if (!image) {
        fputs("Cannot decode the image.\n", stderr);
        return 1;
    }
    size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    if (!width || !height || width > 65535 || height > 65535 || width * height > 64 * 1024 * 1024) {
        fputs("Image dimensions exceed the Sokol limits.\n", stderr);
        CGImageRelease(image);
        return 1;
    }
    CGColorSpaceRef color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(NULL, width, height, 8, 4 * width, color,
        kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(color);
    if (!ctx) {
        fputs("Cannot allocate the bitmap.\n", stderr);
        CGImageRelease(image);
        return 1;
    }
    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextDrawImage(ctx, CGRectMake(0, 0, width, height), image);
    CGImageRelease(image);
    char *error = NULL;
    SokolEngine *engine = NULL;
    if (argc == 3) {
        if (__builtin_available(macOS 13.0, *))
            engine = sokol_v1_create_with_packs(SOKOL_BACKEND_COREML, argv[2], &error);
        else
            fputs("Language packs require macOS 13 or later.\n", stderr);
    } else {
        engine = sokol_v1_create(SOKOL_BACKEND_CPU, &error);
    }
    /* A pack directory opts into script routing and orientation search together. */
    char *result = engine ? sokol_v1_recognize(engine, CGBitmapContextGetData(ctx),
        4 * width * height, width, height, 4 * width, argc == 3 ? SOKOL_FLAG_ANGLES : 0, &error) : NULL;
    CGContextRelease(ctx);
    sokol_v1_destroy(engine);
    int rc = result ? 0 : 1;
    if (result) puts(result);
    if (error) fprintf(stderr, "%s\n", error);
    sokol_v1_free(result);
    sokol_v1_free(error);
    return rc;
}
