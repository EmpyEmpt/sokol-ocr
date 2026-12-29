#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <sys/mman.h>

// Drawing repeated large images through a bitmap context can leave one
// discarded raster per page resident in the CLI. Keep the subsampled
// buffer private and release its pages immediately after resampling.
static bool scale_progressive(CGImageRef image, CGColorSpaceRef space,
                              uint8_t *output, uint32_t w, uint32_t h) {
    size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    if (!width || !height || width > (24 * 1024 * 1024) / height) return false;
    size_t bytes = width * height * 4;
    void *pixels = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (pixels == MAP_FAILED) return false;
    @try {
        vImage_CGImageFormat format = {
            .bitsPerComponent = 8, .bitsPerPixel = 32, .colorSpace = space,
            .bitmapInfo = kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big,
        };
        vImage_Buffer src = {pixels, height, width, width * 4};
        vImage_Buffer dst = {output, h, w, (size_t)w * 4};
        if (vImageBuffer_InitWithCGImage(&src, &format, NULL, image, kvImageNoAllocate) != kvImageNoError)
            return false;
        // The same spatial filter applies to all four independent channels.
        return vImageScale_ARGB8888(&src, &dst, NULL, kvImageNoFlags) == kvImageNoError;
    } @finally {
        munmap(pixels, bytes);
    }
}

// ImageIO can subsample JPEG in the decoder. Never use an embedded preview:
// it may be stale, differently oriented, or omit part of the original page.
bool sokol_jpeg_thumbnail(const uint8_t *input, size_t length, uint32_t width, uint32_t height,
                          uint8_t *output, uint32_t w, uint32_t h, uint32_t subsample) {
    @autoreleasepool {
        CGImageSourceRef source = NULL;
        CGImageRef image = NULL;
        CGColorSpaceRef space = NULL;
        CGContextRef context = NULL;
        @try {
            NSData *data = [NSData dataWithBytesNoCopy:(void *)input length:length freeWhenDone:NO];
            // Ask for a lazy, reduced raster on oversized progressive files.
            // ImageIO may ignore a subsampling request. Never draw the image
            // or trigger pixel caching until its dimensions are verified.
            NSDictionary *options = subsample ? @{
                (__bridge NSString *)kCGImageSourceShouldCache: @NO,
                (__bridge NSString *)kCGImageSourceSubsampleFactor: @(subsample),
            } : @{
                (__bridge NSString *)kCGImageSourceShouldCache: @NO,
                (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform: @NO,
                (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @(MAX(w, h)),
            };
            source = CGImageSourceCreateWithData((__bridge CFDataRef)data,
                                                 (__bridge CFDictionaryRef)options);
            if (!source || CGImageSourceGetCount(source) < 1 ||
                !CGImageSourceGetType(source) ||
                !CFEqual(CGImageSourceGetType(source), CFSTR("public.jpeg"))) {
                return false;
            }
            NSDictionary *props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, NULL));
            if ([props[(__bridge NSString *)kCGImagePropertyPixelWidth] unsignedLongLongValue] != width ||
                [props[(__bridge NSString *)kCGImagePropertyPixelHeight] unsignedLongLongValue] != height) {
                return false;
            }
            if (subsample) {
                if (CGImageSourceGetCount(source) != 1 ||
                    CGImageSourceGetStatus(source) != kCGImageStatusComplete) return false;
                image = CGImageSourceCreateImageAtIndex(source, 0, (__bridge CFDictionaryRef)options);
                if (!image || CGImageGetWidth(image) < width / subsample ||
                    CGImageGetHeight(image) < height / subsample ||
                    CGImageGetWidth(image) > (width + subsample - 1) / subsample ||
                    CGImageGetHeight(image) > (height + subsample - 1) / subsample ||
                    CGImageGetBitsPerComponent(image) > 8) return false;
            } else {
                image = CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef)options);
                if (!image || MAX(CGImageGetWidth(image), CGImageGetHeight(image)) > MAX(w, h)) {
                    return false;
                }
            }
            if (CGImageSourceGetStatusAtIndex(source, 0) != kCGImageStatusComplete) return false;
            space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!space) return false;
            if (subsample) {
                return scale_progressive(image, space, output, w, h) &&
                       CGImageSourceGetStatusAtIndex(source, 0) == kCGImageStatusComplete;
            }
            context = CGBitmapContextCreate(output, w, h, 8, (size_t)w * 4, space,
                                            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
            if (!context) return false;
            CGContextSetBlendMode(context, kCGBlendModeCopy);
            CGContextDrawImage(context, CGRectMake(0, 0, w, h), image);
            return true;
        } @catch (NSException *exception) {
            return false;
        } @finally {
            if (context) CGContextRelease(context);
            if (space) CGColorSpaceRelease(space);
            if (image) CGImageRelease(image);
            if (source) CFRelease(source);
        }
    }
}
