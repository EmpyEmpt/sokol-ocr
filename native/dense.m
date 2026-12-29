#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

static bool fail(char *error, size_t length, NSString *message) {
    strlcpy(error, message.UTF8String ?: "Core ML line detection failed", length);
    return false;
}

// These models predict two logits and two signed distances per stride-four
// cell. A generic segmentation head with the same shape is not interchangeable.
void *sokol_dense_open(const char *path, int32_t compute, size_t *side,
                       char *error, size_t length) {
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
            MLMultiArrayConstraint *image = desc.inputDescriptionsByName[@"image"].multiArrayConstraint;
            MLMultiArrayConstraint *maps = desc.outputDescriptionsByName[@"maps"].multiArrayConstraint;
            NSUInteger n = image.shape.count == 4 ? image.shape[2].unsignedIntegerValue : 0;
            if (![meta[@"sokol.detector"] isEqual:@"line-core-v1"] ||
                (n != 1024 && n != 1536) ||
                desc.inputDescriptionsByName.count != 1 || desc.outputDescriptionsByName.count != 1 ||
                image.dataType != MLMultiArrayDataTypeFloat32 ||
                ![image.shape isEqualToArray:@[@1, @1, @(n), @(n)]] ||
                maps.dataType != MLMultiArrayDataTypeFloat32 ||
                ![maps.shape isEqualToArray:@[@1, @4, @(n / 4), @(n / 4)]]) {
                fail(error, length, @"Expected a line-core-v1 image and four stride-four maps");
                return NULL;
            }
            *side = n;
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            fail(error, length, exception.reason);
            return NULL;
        }
    }
}

void sokol_dense_close(void *handle) {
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

bool sokol_dense_predict(void *handle, float *image, float *maps, size_t n,
                         char *error, size_t length) {
    @autoreleasepool {
        @try {
            MLModel *model = (__bridge MLModel *)handle;
            NSError *err = nil;
            MLMultiArray *pixels = array(image, 1, n, &err);
            if (!pixels) return fail(error, length, err.localizedDescription);
            MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"image": [MLFeatureValue featureValueWithMultiArray:pixels]}
                error:&err];
            if (!input) return fail(error, length, err.localizedDescription);
            const size_t s = n / 4;
            MLMultiArray *backing = array(maps, 4, s, &err);
            if (!backing) return fail(error, length, err.localizedDescription);
            MLPredictionOptions *options = [MLPredictionOptions new];
            options.outputBackings = @{@"maps": backing};
            id<MLFeatureProvider> result = [model predictionFromFeatures:input options:options error:&err];
            if (!result) return fail(error, length, err.localizedDescription);
            MLMultiArray *out = [result featureValueForName:@"maps"].multiArrayValue;
            if (out.dataType != MLMultiArrayDataTypeFloat32 || (size_t)out.count != 4 * s * s ||
                ![out.shape isEqualToArray:backing.shape])
                return fail(error, length, @"Unexpected dense detector output");
            if (out == backing) return true;
            // Core ML can substitute a strided backing for the requested array.
            if (out.strides[3].integerValue == 1 && out.strides[2].unsignedIntegerValue == s &&
                out.strides[1].unsignedIntegerValue == s * s) {
                const void *bytes = out.dataPointer;
                if (!bytes) return fail(error, length, @"Missing dense detector output");
                memmove(maps, bytes, 4 * s * s * sizeof(float));
            } else {
                for (size_t k = 0; k < 4; ++k)
                    for (size_t y = 0; y < s; ++y)
                        for (size_t x = 0; x < s; ++x) {
                            NSNumber *v = out[@[@0, @(k), @(y), @(x)]];
                            if (!v) return fail(error, length, @"Incomplete dense detector output");
                            maps[(k * s + y) * s + x] = v.floatValue;
                        }
            }
            return true;
        } @catch (NSException *exception) {
            return fail(error, length, exception.reason);
        }
    }
}
