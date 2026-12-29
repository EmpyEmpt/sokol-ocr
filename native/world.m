#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

static bool fail(char *error, size_t size, NSString *message) {
    strlcpy(error, message.UTF8String ?: "Core ML operation failed", size);
    return false;
}

// The decoder's label order travels with each package. Check the requested
// recognizer before running, even if a different package has the same shape.
void *sokol_world_open(const char *path, const char *name, int32_t compute,
                       char *symbols, size_t capacity, char *error, size_t error_size) {
    @autoreleasepool {
        @try {
            NSURL *url = [NSURL fileURLWithFileSystemRepresentation:path
                                                        isDirectory:YES relativeToURL:nil];
            MLModelConfiguration *config = [MLModelConfiguration new];
            if (compute == 3) {
                if (@available(macOS 13.0, *)) {
                    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                } else {
                    fail(error, error_size, @"CPU and Neural Engine requires macOS 13");
                    return NULL;
                }
            } else {
                config.computeUnits = (MLComputeUnits)compute;
            }
            NSError *err = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&err];
            if (!model) {
                fail(error, error_size, err.localizedDescription);
                return NULL;
            }
            MLModelDescription *desc = model.modelDescription;
            NSDictionary *metadata = desc.metadata[MLModelCreatorDefinedKey];
            NSString *alphabet = metadata[@"sokol.world.symbols"];
            MLMultiArrayConstraint *input = desc.inputDescriptionsByName[@"image"].multiArrayConstraint;
            NSDictionary *outs = desc.outputDescriptionsByName;
            if (![metadata[@"sokol.world.model"] isEqual:[NSString stringWithUTF8String:name]] ||
                ![alphabet isKindOfClass:NSString.class] || ![alphabet hasSuffix:@" "] ||
                ![alphabet getCString:symbols maxLength:capacity encoding:NSUTF8StringEncoding] ||
                desc.inputDescriptionsByName.count != 1 || input.shape.count != 4 ||
                input.shape[1].integerValue != 1 || input.shape[2].integerValue != 48 ||
                input.dataType != MLMultiArrayDataTypeFloat32 ||
                [outs[@"ids"] multiArrayConstraint].dataType != MLMultiArrayDataTypeInt32 ||
                [outs[@"scores"] multiArrayConstraint].dataType != MLMultiArrayDataTypeFloat32) {
                fail(error, error_size, @"Unexpected language package, label order or model interface");
                return NULL;
            }
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            fail(error, error_size, exception.reason);
            return NULL;
        }
    }
}

// Fixed-width language packs differ in their batch dimension. Report only
// the two geometries for which the reader has matching CTC buffers.
int32_t sokol_world_batch(void *handle) {
    @autoreleasepool {
        @try {
            MLModel *model = (__bridge MLModel *)handle;
            NSArray<NSNumber *> *shape =
                model.modelDescription.inputDescriptionsByName[@"image"].multiArrayConstraint.shape;
            if (shape.count != 4 || shape[3].integerValue != 640) return 0;
            NSInteger batch = shape[0].integerValue;
            return batch == 2 || batch == 4 ? (int32_t)batch : 0;
        } @catch (NSException *exception) {
            return 0;
        }
    }
}

void sokol_world_close(void *handle) {
    @autoreleasepool {
        __unused MLModel *model = (__bridge_transfer MLModel *)handle;
    }
}

static bool copy_rows(MLMultiArray *src, MLMultiArray *backing, void *dst,
                      MLMultiArrayDataType type, size_t count, size_t steps) {
    if (src && src == backing) return true;
    if (src.dataType != type || ![src.shape isEqualToArray:@[@(count), @(steps)]]) return false;
    // The exported model has two small B x T arrays of 32-bit values. On
    // strided output views let Core ML check the memory offset for each item.
    if (src.strides[1].integerValue == 1 && src.strides[0].unsignedIntegerValue == steps) {
        const void *bytes = src.dataPointer;
        if (!bytes) return false;
        memmove(dst, bytes, count * steps * sizeof(int32_t));
        return true;
    }
    for (size_t i = 0; i < count * steps; ++i) {
        NSNumber *value = src[@[@(i / steps), @(i % steps)]];
        if (!value) return false;
        if (type == MLMultiArrayDataTypeInt32) ((int32_t *)dst)[i] = value.intValue;
        else ((float *)dst)[i] = value.floatValue;
    }
    return true;
}

bool sokol_world_predict(void *handle, const float *data, size_t count, size_t width,
                          int32_t *ids, float *scores, char *error, size_t error_size) {
    @autoreleasepool {
        @try {
            MLModel *model = (__bridge MLModel *)handle;
            NSError *err = nil;
            MLMultiArray *image = [[MLMultiArray alloc]
                initWithDataPointer:(void *)data shape:@[@(count), @1, @48, @(width)]
                dataType:MLMultiArrayDataTypeFloat32
                strides:@[@(48 * width), @(48 * width), @(width), @1]
                deallocator:nil error:&err];
            if (!image) return fail(error, error_size, err.localizedDescription);
            MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"image": [MLFeatureValue featureValueWithMultiArray:image]}
                error:&err];
            if (!input) return fail(error, error_size, err.localizedDescription);
            // The caller owns both arrays for the duration of this synchronous call.
            // Core ML can choose a separate result for either feature.
            NSArray *shape = @[@(count), @(width / 8)];
            NSArray *strides = @[@(width / 8), @1];
            MLMultiArray *idBacking = [[MLMultiArray alloc]
                initWithDataPointer:ids shape:shape dataType:MLMultiArrayDataTypeInt32
                strides:strides deallocator:nil error:&err];
            if (!idBacking) return fail(error, error_size, err.localizedDescription);
            MLMultiArray *scoreBacking = [[MLMultiArray alloc]
                initWithDataPointer:scores shape:shape dataType:MLMultiArrayDataTypeFloat32
                strides:strides deallocator:nil error:&err];
            if (!scoreBacking) return fail(error, error_size, err.localizedDescription);
            MLPredictionOptions *options = [MLPredictionOptions new];
            options.outputBackings = @{@"ids": idBacking, @"scores": scoreBacking};
            id<MLFeatureProvider> result = [model predictionFromFeatures:input options:options error:&err];
            if (!result) return fail(error, error_size, err.localizedDescription);
            if (!copy_rows([result featureValueForName:@"ids"].multiArrayValue, idBacking, ids,
                           MLMultiArrayDataTypeInt32, count, width / 8) ||
                !copy_rows([result featureValueForName:@"scores"].multiArrayValue, scoreBacking, scores,
                           MLMultiArrayDataTypeFloat32, count, width / 8))
                return fail(error, error_size, @"Expected CTC class IDs and scores [batch, width/8]");
            return true;
        } @catch (NSException *exception) {
            return fail(error, error_size, exception.reason);
        }
    }
}

// Validate the supplied dictionary against this build's script alphabet.
// Blank is an empty string. The supported alphabets contain only BMP scalars.
bool sokol_world_dictionary(const uint8_t *data, size_t length, const uint32_t *expected, size_t count) {
    @autoreleasepool {
        @try {
            NSData *bytes = [NSData dataWithBytes:data length:length];
            NSArray *labels = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:NULL];
            if (![labels isKindOfClass:NSArray.class] || labels.count != count ||
                count == 0 || ![labels[0] isEqual:@""]) return false;
            for (size_t i = 1; i < count; ++i) {
                NSString *symbol = labels[i];
                if (![symbol isKindOfClass:NSString.class] || symbol.length != 1 ||
                    [symbol characterAtIndex:0] != expected[i]) return false;
            }
            return true;
        } @catch (NSException *exception) {
            return false;
        }
    }
}

// Stable ICU C ABI provided by the system's libicucore. The SDK ships the
// symbols without the developer headers. Use one paragraph per CTC line.
typedef struct UBiDi UBiDi;
extern UBiDi *ubidi_open(void);
extern void ubidi_close(UBiDi *);
extern void ubidi_setReorderingMode(UBiDi *, int32_t);
extern void ubidi_setPara(UBiDi *, const uint16_t *, int32_t, uint8_t, uint8_t *, int32_t *);
extern int32_t ubidi_writeReordered(UBiDi *, uint16_t *, int32_t, uint16_t, int32_t *);
extern void ubidi_getVisualMap(UBiDi *, int32_t *, int32_t *);

bool sokol_world_read_order(const uint16_t *src, int32_t length, uint16_t *dst, int32_t *order) {
    UBiDi *line = ubidi_open();
    if (!line) return false;
    int32_t status = 0;
    // UBIDI_REORDER_INVERSE_LIKE_DIRECT, an RTL base level, and the same
    // KEEP_BASE_COMBINING | DO_MIRRORING flags as the renderer. The CTC
    // alphabet excludes bidi controls. No marks may be inserted or deleted.
    ubidi_setReorderingMode(line, 5);
    ubidi_setPara(line, src, length, 1, NULL, &status);
    int32_t n = ubidi_writeReordered(line, dst, length, 1 | 2, &status);
    if (status <= 0 && n == length) ubidi_getVisualMap(line, order, &status);
    ubidi_close(line);
    return status <= 0 && n == length;
}
