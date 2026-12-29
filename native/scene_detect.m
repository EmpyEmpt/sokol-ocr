#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

static bool fail(char *error, size_t length, NSString *message) {
    strlcpy(error, message.UTF8String ?: "Core ML text detection failed", length);
    return false;
}

// Only the detector pack uses normalized BGR and returns a full-resolution
// probability map. Never accept a similarly shaped recognizer as a detector.
void *sokol_scene_detect_open(const char *path, int32_t compute, size_t *side,
                              bool *small, char *error, size_t length) {
    @autoreleasepool {
        @try {
            NSURL *url = [NSURL fileURLWithFileSystemRepresentation:path
                                                       isDirectory:YES relativeToURL:nil];
            MLModelConfiguration *config = [MLModelConfiguration new];
            if (compute == 3) {
                if (@available(macOS 13.0, *)) {
                    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                } else {
                    fail(error, length, @"CPU and Neural Engine requires macOS 13");
                    return NULL;
                }
            } else {
                config.computeUnits = (MLComputeUnits)compute;
            }
            NSError *err = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&err];
            if (!model) {
                fail(error, length, err.localizedDescription);
                return NULL;
            }
            MLModelDescription *desc = model.modelDescription;
            NSDictionary *meta = desc.metadata[MLModelCreatorDefinedKey];
            NSString *variant = meta[@"sokol.detector.variant"];
            MLMultiArrayConstraint *input = desc.inputDescriptionsByName[@"image"].multiArrayConstraint;
            MLMultiArrayConstraint *output = desc.outputDescriptionsByName[@"probability"].multiArrayConstraint;
            NSUInteger n = input.shape.count == 4 ? input.shape[2].unsignedIntegerValue : 0;
            if (![meta[@"sokol.detector"] isEqual:@"pp-ocrv6-bgr-db-v1"] ||
                (![variant isEqual:@"tiny"] && ![variant isEqual:@"small"]) ||
                (n != 960 && n != 1280 && n != 1536) ||
                desc.inputDescriptionsByName.count != 1 || desc.outputDescriptionsByName.count != 1 ||
                input.dataType != MLMultiArrayDataTypeFloat32 ||
                ![input.shape isEqualToArray:@[@1, @3, @(n), @(n)]] ||
                output.dataType != MLMultiArrayDataTypeFloat32 ||
                ![output.shape isEqualToArray:@[@1, @1, @(n), @(n)]]) {
                fail(error, length, @"Unexpected detector metadata, dimensions or tensor type");
                return NULL;
            }
            *side = n;
            *small = [variant isEqual:@"small"];
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            fail(error, length, exception.reason);
            return NULL;
        }
    }
}

void sokol_scene_detect_close(void *handle) {
    @autoreleasepool {
        __unused MLModel *model = (__bridge_transfer MLModel *)handle;
    }
}

static MLMultiArray *array(float *data, size_t channels, size_t n, NSError **err) {
    return [[MLMultiArray alloc]
        initWithDataPointer:data shape:@[@1, @(channels), @(n), @(n)]
        dataType:MLMultiArrayDataTypeFloat32
        strides:@[@(channels * n * n), @(n * n), @(n), @1] deallocator:nil error:err];
}

// The output allocation is idle during preprocessing. Use its four bytes
// per cell for the intermediate RGBA raster rather than a third large buffer.
static bool prepare(const uint8_t *rgba, size_t width, size_t height, size_t stride,
                    size_t w, size_t h, size_t n, float *image, uint8_t *scratch,
                    char *error, size_t length) {
    if (!w || !h || w > n || h > n || stride < width * 4)
        return fail(error, length, @"Invalid detector image dimensions");
    vImage_Buffer source = {(void *)rgba, height, width, stride};
    vImage_Buffer resized = {scratch, h, w, w * 4};
    // All four lanes are scaled identically. Do not interpret A as a color.
    vImage_Error result = vImageScale_ARGB8888(&source, &resized, NULL, kvImageNoFlags);
    if (result != kvImageNoError)
        return fail(error, length, [NSString stringWithFormat:@"Detector resize failed (%ld)", result]);

    // Paddle's inference.yml orders the normalized planes B, G, R. The
    // bottom and right letterbox strips are zero in normalized coordinates.
    for (size_t y = 0; y < h; ++y) {
        const uint8_t *src = scratch + y * w * 4;
        float *b = image + y * n, *g = b + n * n, *r = g + n * n;
        for (size_t x = 0; x < w; ++x) {
            const uint8_t *p = src + x * 4;
            float a = p[3] * (1.0f / 255.0f);
            float white = 255.0f * (1.0f - a);
            b[x] = (p[2] * a + white - 255.0f * 0.485f) * (1.0f / (255.0f * 0.229f));
            g[x] = (p[1] * a + white - 255.0f * 0.456f) * (1.0f / (255.0f * 0.224f));
            r[x] = (p[0] * a + white - 255.0f * 0.406f) * (1.0f / (255.0f * 0.225f));
        }
        if (w < n) {
            memset(b + w, 0, (n - w) * sizeof(float));
            memset(g + w, 0, (n - w) * sizeof(float));
            memset(r + w, 0, (n - w) * sizeof(float));
        }
    }
    for (size_t c = 0; c < 3; ++c)
        memset(image + c * n * n + h * n, 0, (n - h) * n * sizeof(float));
    return true;
}

bool sokol_scene_detect_predict(void *handle, const uint8_t *rgba, size_t width, size_t height,
                                size_t stride, size_t w, size_t h, size_t n,
                                float *image, float *map, char *error, size_t length) {
    @autoreleasepool {
        @try {
            if (!prepare(rgba, width, height, stride, w, h, n, image, (uint8_t *)map, error, length))
                return false;
            MLModel *model = (__bridge MLModel *)handle;
            NSError *err = nil;
            MLMultiArray *pixels = array(image, 3, n, &err);
            if (!pixels) return fail(error, length, err.localizedDescription);
            MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"image": [MLFeatureValue featureValueWithMultiArray:pixels]}
                error:&err];
            if (!input) return fail(error, length, err.localizedDescription);

            MLMultiArray *backing = array(map, 1, n, &err);
            if (!backing) return fail(error, length, err.localizedDescription);
            MLPredictionOptions *options = [MLPredictionOptions new];
            options.outputBackings = @{@"probability": backing};
            id<MLFeatureProvider> result = [model predictionFromFeatures:input options:options error:&err];
            if (!result) return fail(error, length, err.localizedDescription);
            MLMultiArray *out = [result featureValueForName:@"probability"].multiArrayValue;
            if (out.dataType != MLMultiArrayDataTypeFloat32 || (size_t)out.count != n * n ||
                ![out.shape isEqualToArray:backing.shape])
                return fail(error, length, @"Invalid detector probability map");
            if (out == backing) return true;
            // Core ML may decline caller-provided storage. Validate contiguity
            // before copying and let the framework index non-contiguous views.
            if (out.strides[3].integerValue == 1 && out.strides[2].unsignedIntegerValue == n) {
                const void *bytes = out.dataPointer;
                if (!bytes) return fail(error, length, @"Missing detector probability map");
                memmove(map, bytes, n * n * sizeof(float));
            } else {
                for (size_t y = 0; y < h; ++y) {
                    for (size_t x = 0; x < w; ++x) {
                        NSNumber *value = out[@[@0, @0, @(y), @(x)]];
                        if (!value) return fail(error, length, @"Invalid detector map index");
                        map[y * n + x] = value.floatValue;
                    }
                }
            }
            return true;
        } @catch (NSException *exception) {
            return fail(error, length, exception.reason);
        }
    }
}
