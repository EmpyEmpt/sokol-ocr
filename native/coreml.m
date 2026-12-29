#import "coreml.h"
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
#include <sys/sysctl.h>

// The Rust owner serializes access to each model. One surface is reused
// for packed outputs. The ordinary flexible reader keeps no backing.
@interface SokolCTCSession : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLMultiArray *surface;
@property(nonatomic) size_t lanes;
@property(nonatomic) uint64_t widths;
@property(nonatomic) bool half;
@end
@implementation SokolCTCSession
@end

static bool fail(char *error, size_t size, NSString *message) {
    strlcpy(error, message.UTF8String ?: "Core ML operation failed", size);
    return false;
}

static NSURL *directory(const char *path) {
    return [NSURL fileURLWithFileSystemRepresentation:path isDirectory:YES relativeToURL:nil];
}

bool sokol_coreml_environment(char *root, size_t root_size, char *os_build, size_t build_size,
                              char *error, size_t error_size) {
    @autoreleasepool {
        @try {
            NSError *err = nil;
            NSURL *url = [NSFileManager.defaultManager URLForDirectory:NSCachesDirectory
                                                             inDomain:NSUserDomainMask
                                                    appropriateForURL:nil create:YES error:&err];
            if (!url) return fail(error, error_size, err.localizedDescription);
            if (![url getFileSystemRepresentation:root maxLength:root_size])
                return fail(error, error_size, @"User cache path is too long");
            if (sysctlbyname("kern.osversion", os_build, &build_size, NULL, 0) != 0)
                return fail(error, error_size, @"Cannot determine macOS build");
            return true;
        } @catch (NSException *exception) {
            return fail(error, error_size, exception.reason);
        }
    }
}

bool sokol_coreml_compile(const char *source, const char *destination, char *error, size_t error_size) {
    @autoreleasepool {
        @try {
            NSError *err = nil;
            NSURL *tmp = [MLModel compileModelAtURL:directory(source) error:&err];
            if (!tmp) return fail(error, error_size, err.localizedDescription);
            NSFileManager *fm = NSFileManager.defaultManager;
            if (![fm moveItemAtURL:tmp toURL:directory(destination) error:&err]) {
                [fm removeItemAtURL:tmp error:nil];
                return fail(error, error_size, err.localizedDescription);
            }
            return true;
        } @catch (NSException *exception) {
            return fail(error, error_size, exception.reason);
        }
    }
}

// macOS 13 allows one variable input. Its last row carries the strip
// barriers, sampled at the ends of two- and four-pixel groups in the graph.
// Bit i denotes a supported width of 64*i.
static uint64_t row_widths(MLModelDescription *desc) {
    MLMultiArrayConstraint *input = desc.inputDescriptionsByName[@"image"].multiArrayConstraint;
    if (desc.inputDescriptionsByName.count != 1 || input.shape.count != 4 ||
        input.shape[2].integerValue != 33 || input.shape[0].integerValue != 1 ||
        ![desc.metadata[MLModelCreatorDefinedKey][@"sokol.mode"] isEqual:@"mask-rowslice"])
        return 0;
    NSInteger limit = input.shape[3].integerValue;
    if (limit < 1024 || limit > 2048 || limit % 64) return 0;
    NSArray<NSArray<NSNumber *>*> *variants = input.shapeConstraint.enumeratedShapes;
    if (variants.count < 2 || variants.count > 4) return 0;
    uint64_t widths = 0;
    for (NSArray<NSNumber *> *dims in variants) {
        if (dims.count != 4 || dims[0].integerValue != 1 ||
            dims[1].integerValue != 1 || dims[2].integerValue != 33) return 0;
        NSInteger width = dims[3].integerValue;
        if (width < 128 || width > limit || width % 64) return 0;
        widths |= UINT64_C(1) << (width / 64);
    }
    return widths & (UINT64_C(1) << (limit / 64)) ? widths : 0;
}

static bool check_model(MLModelDescription *desc, const uint8_t *alphabet, size_t alphabet_size,
                        size_t height, size_t classes, char *error, size_t error_size) {
    MLMultiArrayConstraint *input = desc.inputDescriptionsByName[@"image"].multiArrayConstraint;
    MLMultiArrayConstraint *output = desc.outputDescriptionsByName[@"logits"].multiArrayConstraint;
    bool rows = row_widths(desc) != 0;
    if (rows && (height != 32 || (classes != 448 && classes != 8192) ||
                 output.dataType != MLMultiArrayDataTypeFloat16))
        return fail(error, error_size, @"Invalid packed row model");
    // The wider reader has exactly one fixed lane. Bound the FP16 tensor
    // to 8 MiB and require the class dimension before the first prediction.
    if (classes == 16384 && (desc.inputDescriptionsByName.count != 3 ||
        ![input.shape isEqualToArray:@[@1,@1,@32,@1024]] ||
        ![output.shape isEqualToArray:@[@1,@256,@16384]] ||
        output.dataType != MLMultiArrayDataTypeFloat16))
        return fail(error, error_size, @"Expected fixed FP16 CJK logits [1,256,16384]");
    if (desc.inputDescriptionsByName.count == 3) {
        if (input.shape.count != 4) return fail(error, error_size, @"Invalid packed input");
        NSNumber *batch = input.shape.firstObject;
        NSInteger count = batch.integerValue;
        MLMultiArrayConstraint *m2 = desc.inputDescriptionsByName[@"mask2"].multiArrayConstraint;
        MLMultiArrayConstraint *m4 = desc.inputDescriptionsByName[@"mask4"].multiArrayConstraint;
        if (height != 32 || (count != 1 && count != 2 && count != 4)
            || (classes == 8192 && (count > 2 || output.dataType != MLMultiArrayDataTypeFloat16))
            || ![desc.metadata[MLModelCreatorDefinedKey][@"sokol.mode"] isEqual:@"mask"]
            || input.shape[3].integerValue != 1024
            || ![m2.shape isEqualToArray:@[batch,@1,@1,@512]]
            || ![m4.shape isEqualToArray:@[batch,@1,@1,@256]]
            || m2.dataType != MLMultiArrayDataTypeFloat32 || m4.dataType != MLMultiArrayDataTypeFloat32)
            return fail(error, error_size, @"Invalid packed mask shape");
    }
    if ((desc.inputDescriptionsByName.count != 1 && desc.inputDescriptionsByName.count != 3) ||
        input.dataType != MLMultiArrayDataTypeFloat32 ||
        input.shape.count != 4 || input.shape[1].integerValue != 1 ||
        input.shape[2].unsignedIntegerValue != height + rows ||
        (output.dataType != MLMultiArrayDataTypeFloat32 &&
         !((classes == 448 || classes == 8192 || classes == 16384) && output.dataType == MLMultiArrayDataTypeFloat16)))
        return fail(error, error_size, [NSString stringWithFormat:
            @"Unexpected logits type or float32 image shape [B,1,%zu,W]", height]);

    // A model with the same class count but a different order decodes to plausible garbage.
    NSString *json = desc.metadata[MLModelCreatorDefinedKey][@"sokol.alphabet"];
    if (![json isKindOfClass:NSString.class])
        return fail(error, error_size, @"Missing sokol.alphabet model metadata");
    NSData *actual = [json dataUsingEncoding:NSUTF8StringEncoding];
    NSData *expected = [NSData dataWithBytes:alphabet length:alphabet_size];
    NSArray *labels = [NSJSONSerialization JSONObjectWithData:actual options:0 error:NULL];
    if (![labels isKindOfClass:NSArray.class] || labels.count != classes ||
        ![labels isEqual:[NSJSONSerialization JSONObjectWithData:expected options:0 error:NULL]])
        return fail(error, error_size, @"Model alphabet does not match the decoder");
    if (output.shape.count && (output.shape.count != 3 ||
        output.shape[2].unsignedIntegerValue != labels.count))
        return fail(error, error_size, @"Expected logits [B,T,alphabet size]");
    return true;
}

void *sokol_coreml_open(const char *path, int32_t compute, const uint8_t *alphabet,
                        size_t alphabet_size, size_t height, size_t classes, char *error, size_t error_size) {
    @autoreleasepool {
        @try {
            MLModelConfiguration *config = [MLModelConfiguration new];
            if (compute == 3) {
                if (@available(macOS 13.0, *)) {
                    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                } else {
                    fail(error, error_size, @"Selecting CPU and Neural Engine requires macOS 13");
                    return NULL;
                }
            } else {
                config.computeUnits = (MLComputeUnits)compute;
            }
            NSError *err = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:directory(path)
                                              configuration:config error:&err];
            if (!model) {
                fail(error, error_size, err.localizedDescription);
                return NULL;
            }
            if (!check_model(model.modelDescription, alphabet, alphabet_size, height, classes, error, error_size))
                return NULL;
#if defined(__arm64__)
            // The original flexible student with a 16-channel stem can trap
            // inside BNNS before Core ML returns an error on the ANE path.
            NSDictionary *metadata = model.modelDescription.metadata[MLModelCreatorDefinedKey];
            if ((compute == MLComputeUnitsAll || compute == 3) &&
                [metadata[@"sokol.arch"] isEqual:@"sokol-student-v1"] &&
                ![metadata[@"sokol.stem_channels"] isEqual:@"32"]) {
                fail(error, error_size, @"Re-export this student with training/student_export.py "
                     @"before using the Neural Engine, or select coreml-cpu or coreml-gpu");
                return NULL;
            }
#endif
            SokolCTCSession *session = [SokolCTCSession new];
            MLModelDescription *desc = model.modelDescription;
            session.model = model;
            session.widths = row_widths(desc);
            session.lanes = desc.inputDescriptionsByName.count == 3
                ? desc.inputDescriptionsByName[@"image"].multiArrayConstraint.shape[0].unsignedIntegerValue
                : session.widths != 0;
            session.half = desc.outputDescriptionsByName[@"logits"].multiArrayConstraint.dataType ==
                           MLMultiArrayDataTypeFloat16;
            return (__bridge_retained void *)session;
        } @catch (NSException *exception) {
            fail(error, error_size, exception.reason);
            return NULL;
        }
    }
}

void sokol_coreml_close(void *handle) {
    @autoreleasepool {
        __unused SokolCTCSession *session = (__bridge_transfer SokolCTCSession *)handle;
    }
}

// Shape and dtype were checked before accessing the storage. Some backends
// return views with padding or transposed axes, even for the same ML program.
static bool copy_logits(MLMultiArray *array, const float *src, size_t count, float *dst,
                        size_t batch, size_t steps, size_t classes) {
    NSArray<NSNumber *> *strides = array.strides;
    if (!src || !count || strides.count != 3) return false;
    size_t sizes[] = {batch, steps, classes};
    size_t stride[3], remaining = count - 1;
    for (size_t i = 0; i < 3; ++i) {
        NSInteger s = strides[i].integerValue;
        if (s < 0 || (sizes[i] > 1 && (size_t)s > remaining / (sizes[i] - 1))) return false;
        stride[i] = (size_t)s;
        remaining -= stride[i] * (sizes[i] - 1);
    }
    if (stride[2] == 1 && stride[1] == classes && (batch == 1 || stride[0] == steps * classes)) {
        memmove(dst, src, batch * steps * classes * sizeof(float));
        return true;
    }
    for (size_t b = 0; b < batch; ++b) {
        for (size_t t = 0; t < steps; ++t) {
            const float *row = src + b * stride[0] + t * stride[1];
            for (size_t c = 0; c < classes; ++c) *dst++ = row[c * stride[2]];
        }
    }
    return true;
}

void sokol_coreml_widen(const uint16_t *src, size_t n, float *dst) {
    for (size_t i = 0; i < n; ++i) {
        _Float16 v;
        memcpy(&v, src + i, sizeof(v));
        dst[i] = v;
    }
}

size_t sokol_coreml_lanes(void *handle) {
    return ((__bridge SokolCTCSession *)handle).lanes;
}

uint64_t sokol_coreml_row_widths(void *handle) {
    return ((__bridge SokolCTCSession *)handle).widths;
}

bool sokol_coreml_half(void *handle) {
    return ((__bridge SokolCTCSession *)handle).half;
}

#include <math.h>

// Most script logits are blank or far below the posterior cutoff. Record the
// row maximum while checking all cells, including unused strip padding.
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
static inline float16x8_t half8(const uint16_t *src) {
    return vreinterpretq_f16_u16(vld1q_u16(src));
}
#endif

static inline float get_half(const uint16_t *src) {
    _Float16 x;
    memcpy(&x, src, sizeof(x));
    return x;
}

bool sokol_coreml_peaks(const uint16_t *src, size_t count, size_t classes, float *peaks) {
    if (!classes || classes % 32) return false;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float16x8_t low01 = vdupq_n_f16(0.f), low23 = low01;
#endif
    for (size_t t = 0; t < count; ++t) {
        const uint16_t *row = src + classes * t;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float16x8_t a = vdupq_n_f16(-INFINITY), b = a, c = a, d = a;
        for (size_t i = 0; i < classes; i += 32) {
            float16x8_t v = half8(row+i), w = half8(row+i+8);
            float16x8_t x = half8(row+i+16), y = half8(row+i+24);
            a = vmaxq_f16(a, v);
            b = vmaxq_f16(b, w);
            c = vmaxq_f16(c, x);
            d = vmaxq_f16(d, y);
            low01 = vminq_f16(low01, vminq_f16(v, w));
            low23 = vminq_f16(low23, vminq_f16(x, y));
        }
        // FMAX and FMIN propagate NaN. Both signs of infinity are faults.
        peaks[t] = vmaxvq_f16(vmaxq_f16(vmaxq_f16(a, b), vmaxq_f16(c, d)));
        if (!isfinite(peaks[t])) return false;
#else
        float top = -INFINITY;
        for (size_t i = 0; i < classes; ++i) {
            float x = get_half(row+i);
            if (!isfinite(x)) return false;
            if (x > top) top = x;
        }
        peaks[t] = top;
#endif
    }
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (!isfinite((float)vminvq_f16(vminq_f16(low01, low23)))) return false;
#endif
    return true;
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// Assign one bit per potentially active class. Each lane contributes a
// distinct power of two, so each horizontal sum is also a bitwise union.
static inline uint32_t active_classes(const uint16_t *src, float16x8_t threshold) {
    const uint16x8_t lo = {1, 2, 4, 8, 16, 32, 64, 128};
    uint16x8_t hi = vshlq_n_u16(lo, 8);
    uint16x8_t a = vandq_u16(vcgeq_f16(half8(src), threshold), lo);
    uint16x8_t b = vandq_u16(vcgeq_f16(half8(src + 8), threshold), hi);
    uint16x8_t c = vandq_u16(vcgeq_f16(half8(src + 16), threshold), lo);
    uint16x8_t d = vandq_u16(vcgeq_f16(half8(src + 24), threshold), hi);
    return vaddvq_u16(vorrq_u16(a, b)) | ((uint32_t)vaddvq_u16(vorrq_u16(c, d)) << 16);
}
#endif

size_t sokol_coreml_token(const uint16_t *src, size_t classes, float top, float *confidence) {
    if (get_half(src) == top) return 0;
    size_t index = 0;
    float sum = 0.f;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // An included FP16 logit is always at least the nearest FP16 value
    // to the cutoff. Keep equality here and do the exact FP32 check below.
    float16x8_t threshold = vdupq_n_f16((_Float16)(top - 16.f));
#endif
    for (size_t i = 0; i < classes; i += 32) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        uint32_t active = active_classes(src + i, threshold);
        for (; active; active &= active - 1) {
            size_t k = i + __builtin_ctz(active);
#else
        for (size_t k = i; k < i + 32; ++k) {
#endif
            // Low bits first preserve ties and FP32 summation order.
            float x = get_half(src + k);
            if (!index && x == top) index = k;
            float diff = x - top;
            if (diff > -16.f) sum += expf(diff);
        }
    }
    *confidence = 1.f / sum;
    return index;
}

// A CJK classifier produces up to 8 MiB per packed prediction. Keep that
// matrix inside Core ML and read winners while its IO surface is mapped.
static MLMultiArray *packed_backing(SokolCTCSession *session, NSArray<NSNumber *> *shape,
                                    size_t rows, size_t classes, NSError **err) {
    if ([session.surface.shape isEqualToArray:shape]) return session.surface;
    CVPixelBufferRef pixels = NULL;
    NSDictionary *attrs = @{(__bridge id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
    CVReturn status = CVPixelBufferCreate(kCFAllocatorDefault, classes, rows,
        kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attrs, &pixels);
    if (status == kCVReturnSuccess) {
        @try {
            // Some devices pad each physical row more than others.
            session.surface = CVPixelBufferGetBytesPerRow(pixels) == classes * sizeof(uint16_t)
                ? [[MLMultiArray alloc] initWithPixelBuffer:pixels shape:shape] : nil;
        } @finally {
            CVPixelBufferRelease(pixels);
        }
    } else {
        session.surface = nil;
    }
    if (!session.surface) {
        session.surface = [[MLMultiArray alloc] initWithShape:shape
            dataType:MLMultiArrayDataTypeFloat16 error:err];
    }
    return session.surface;
}

static bool dense_scores(MLMultiArray *src, size_t batch, size_t steps, size_t classes) {
    NSArray<NSNumber *> *s = src.strides;
    return s.count == 3 && s[2].integerValue == 1 && s[1].unsignedIntegerValue == classes &&
           (batch == 1 || s[0].unsignedIntegerValue == steps * classes);
}

static bool read_packed_scores(MLMultiArray *src, size_t batch, size_t steps,
                               size_t classes, void *target, bool widen) {
    if (@available(macOS 12.3, *)) {
        const size_t count = batch * steps;
        __block bool valid = false;
        [src getBytesWithHandler:^(const void *bytes, NSInteger size) {
            if (!bytes || size < 0 || (size_t)size / sizeof(uint16_t) < count * classes) return;
            const uint16_t *data = bytes;
            if (widen) {
                sokol_coreml_widen(data, count * classes, (float *)target);
                valid = true;
                return;
            }
            SokolToken *tokens = (SokolToken *)target;
            float peaks[1024];
            if (count > 1024 || !sokol_coreml_peaks(data, count, classes, peaks)) return;
            for (size_t i = 0; i < count; ++i) {
                float confidence = 0;
                size_t index = sokol_coreml_token(data + i * classes, classes, peaks[i], &confidence);
                tokens[i] = (SokolToken){ (uint32_t)index, confidence };
            }
            valid = true;
        }];
        return valid;
    }
    return false;
}

bool sokol_coreml_predict_typed(void *handle, const float *image, size_t length, size_t batch, size_t height,
                          size_t width, void *output, bool half, bool tokens, size_t steps, size_t classes,
                          char *error, size_t error_size) {
    @autoreleasepool {
        @try {
            MLModel *model = ((__bridge SokolCTCSession *)handle).model;
            NSError *err = nil;
            size_t lanes = sokol_coreml_lanes(handle);
            bool rows = sokol_coreml_row_widths(handle) != 0;
            if ((lanes && (lanes != batch || height != 32 || (!rows && width != 1024)))
                || length != batch*width*height + (rows ? width : lanes*768))
                return fail(error, error_size, @"Invalid model input and masks length");
            height += rows;
            // Core ML consumes these borrowed pixels synchronously, with no free callback.
            MLMultiArray *pixels = [[MLMultiArray alloc]
                initWithDataPointer:(void *)image shape:@[@(batch), @1, @(height), @(width)]
                dataType:MLMultiArrayDataTypeFloat32
                strides:@[@(height * width), @(height * width), @(width), @1]
                deallocator:nil error:&err];
            if (!pixels) return fail(error, error_size, err.localizedDescription);
            MLFeatureValue *value = [MLFeatureValue featureValueWithMultiArray:pixels];
            if (![model.modelDescription.inputDescriptionsByName[@"image"] isAllowedValue:value])
                return fail(error, error_size, @"Unsupported input shape for this model");
            NSDictionary *features = @{@"image": value};
            if (lanes && !rows) {
                const float *mask = image + batch*height*width;
                MLMultiArray *m2 = [[MLMultiArray alloc]
                    initWithDataPointer:(void *)mask shape:@[@(batch),@1,@1,@512]
                    dataType:MLMultiArrayDataTypeFloat32 strides:@[@512,@512,@512,@1]
                    deallocator:nil error:&err];
                if (!m2) return fail(error, error_size, err.localizedDescription);
                MLMultiArray *m4 = [[MLMultiArray alloc]
                    initWithDataPointer:(void *)(mask+batch*512) shape:@[@(batch),@1,@1,@256]
                    dataType:MLMultiArrayDataTypeFloat32 strides:@[@256,@256,@256,@1]
                    deallocator:nil error:&err];
                if (!m4) return fail(error, error_size, err.localizedDescription);
                features = @{@"image":value,@"mask2":[MLFeatureValue featureValueWithMultiArray:m2],
                             @"mask4":[MLFeatureValue featureValueWithMultiArray:m4]};
            }
            MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:features error:&err];
            if (!input) return fail(error, error_size, err.localizedDescription);

            bool widen = !half && lanes && sokol_coreml_half(handle);
            half |= widen;
            MLMultiArrayDataType dtype = half ? MLMultiArrayDataTypeFloat16 : MLMultiArrayDataTypeFloat32;
            if (sokol_coreml_half(handle) != half)
                return fail(error, error_size, @"Model and caller output precision disagree");
            if (tokens && (!half || !lanes || !steps || steps > 1024 / batch ||
                           (classes != 8192 && classes != 448 && classes != 16384)))
                return fail(error, error_size, @"Invalid packed score dimensions");
            // Packed predictions return script winners or widened primary
            // scores. Other shapes write their full tensor to the caller.
            NSArray<NSNumber *> *shape = @[@(batch), @(steps), @(classes)];
            MLMultiArray *backing = (tokens || widen)
                ? packed_backing((__bridge SokolCTCSession *)handle, shape, batch * steps, classes, &err)
                : [[MLMultiArray alloc]
                initWithDataPointer:output shape:shape
                dataType:dtype
                strides:@[@(steps * classes), @(classes), @1]
                deallocator:nil error:&err];
            if (!backing) return fail(error, error_size, err.localizedDescription);
            MLPredictionOptions *options = [MLPredictionOptions new];
            options.outputBackings = @{@"logits": backing};
            id<MLFeatureProvider> result = [model predictionFromFeatures:input options:options error:&err];
            if (!result) return fail(error, error_size, err.localizedDescription);

            // Flexible models may declare an empty output shape at load time.
            MLMultiArray *out = [result featureValueForName:@"logits"].multiArrayValue;
            if (out.dataType != dtype ||
                (size_t)out.count != batch * steps * classes ||
                ![out.shape isEqualToArray:shape])
                return fail(error, error_size, [NSString stringWithFormat:
                    @"Expected matching logits [%zu,%zu,%zu], received dtype %ld shape %@",
                    batch, steps, classes, (long)out.dataType, out.shape]);

            // Core ML can ignore outputBackings. Consume any contiguous
            // packed output in place, transferring only strided arrays.
            if (tokens || widen) {
                if (dense_scores(out, batch, steps, classes))
                    return read_packed_scores(out, batch, steps, classes, output, widen) ||
                        fail(error, error_size, @"Invalid or non-finite packed logits");
                if (!dense_scores(backing, batch, steps, classes))
                    return fail(error, error_size, @"Invalid packed output strides");
            } else if (out == backing) {
                return true;
            }
            if (half) {
                if (@available(macOS 15.0, *)) {
                    [out transferToMultiArray:backing];
                } else {
                    for (size_t i = 0; i < (size_t)out.count; i++) {
                        NSNumber *value = out[i];
                        if (!value) return fail(error, error_size, @"Invalid Core ML FP16 output offset");
                        backing[i] = value;
                    }
                }
            }
            if (tokens || widen) {
                return read_packed_scores(backing, batch, steps, classes, output, widen) ||
                    fail(error, error_size, @"Invalid or non-finite packed logits");
            }
            if (half) return true;
            float *logits = output;
            __block bool ok = false;
            if (@available(macOS 12.3, *)) {
                [out getBytesWithHandler:^(const void *bytes, NSInteger size) {
                    if (size > 0) ok = copy_logits(out, bytes, (size_t)size / sizeof(float),
                                                   logits, batch, steps, classes);
                }];
            } else {
                // 12.0–12.2 lack a byte-span API. For padded views extending past
                // the logical count, let Core ML do the indexing.
                ok = copy_logits(out, out.dataPointer, (size_t)out.count, logits, batch, steps, classes);
                if (!ok) {
                    for (size_t b = 0; b < batch; ++b) {
                        for (size_t t = 0; t < steps; ++t) {
                            for (size_t c = 0; c < classes; ++c) {
                                NSNumber *x = out[@[@(b), @(t), @(c)]];
                                if (!x) return fail(error, error_size, @"Invalid Core ML logits index");
                                logits[(b * steps + t) * classes + c] = x.floatValue;
                            }
                        }
                    }
                    ok = true;
                }
            }
            return ok || fail(error, error_size, @"Invalid Core ML logits strides or buffer size");
        } @catch (NSException *exception) {
            return fail(error, error_size, exception.reason);
        }
    }
}

bool sokol_coreml_predict(void *handle, const float *image, size_t batch, size_t height,
                          size_t width, float *logits, size_t steps, size_t classes,
                          char *error, size_t error_size) {
    return sokol_coreml_predict_typed(handle, image, batch*height*width, batch, height, width, logits, false, false,
                                      steps, classes, error, error_size);
}
