#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>

// The model file is SOKOLCNN v1, validated by Rust before crossing the ABI.
// Only the classifier weights need padding to complete each 16-channel tile.
// The disk format and the destination logits both use the true class count.
enum {
    Layers = 19, Classes = SOKOL_CLASSES, PaddedClasses = (Classes + 15) / 16 * 16,
    MaxBatch = 16, MaxWidth = 1024
};
_Static_assert((size_t)MaxBatch * (MaxWidth / 4) * Classes <= UINT32_MAX,
               "Metal logits must be addressable by a 32-bit index");
typedef struct {
    uint32_t cin, cout, kw, kh, sx, sy, residual;
} Layer;
static const Layer network[Layers] = {
    {  1, 32, 3, 3, 2, 2, 0}, { 32, 32, 3, 3, 1, 1, 0},
    { 32, 64, 3, 3, 2, 2, 0}, { 64, 64, 3, 3, 1, 1, 0},
    { 64, 64, 3, 3, 1, 1, 1}, { 64, 96, 3, 3, 1, 2, 0},
    { 96, 96, 3, 3, 1, 1, 0}, { 96, 96, 3, 3, 1, 1, 1},
    { 96,128, 3, 3, 1, 2, 0}, {128,160, 1, 2, 1, 1, 0},
    {160,160, 3, 1, 1, 1, 0}, {160,160, 3, 1, 1, 1, 1},
    {160,160, 3, 1, 1, 1, 0}, {160,160, 3, 1, 1, 1, 1},
    {160,160, 3, 1, 1, 1, 0}, {160,160, 3, 1, 1, 1, 1},
    {160,160, 3, 1, 1, 1, 0}, {160,160, 3, 1, 1, 1, 1},
    {160,PaddedClasses, 1, 1, 1, 1, 0},
};

// Mirrors Geometry in sokol.metal. Pitches are measured in scalar elements.
typedef struct {
    uint32_t cin, cout, kw, kh, sx, sy;
    uint32_t width, height, inHeight, inPitch, outPitch, residual;
} Geometry;

@interface SokolMetal : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> stem, conv16x32, conv8x16, classify;
    id<MTLBuffer> weights[Layers];
    id<MTLBuffer> input, features[2], output;
}
@end
@implementation SokolMetal
@end

static bool fail(char *error, size_t capacity, NSString *message) {
    strlcpy(error, message.UTF8String ?: "Metal operation failed", capacity);
    return false;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                           NSString *name, char *error, size_t capacity) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    NSError *err = nil;
    id<MTLComputePipelineState> state = fn ? [device newComputePipelineStateWithFunction:fn
                                                                                  error:&err] : nil;
    if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < 32) {
        fail(error, capacity, [NSString stringWithFormat:@"Metal kernel %@: %@", name,
                               err.localizedDescription ?: @"unsupported SIMD geometry"]);
        return nil;
    }
    return state;
}

// Convert folded OHWI weights to a half-precision [kernel y, kernel x, I, O]
// matrix followed by full-precision bias values. Output channel counts are
// multiples of 16 on the GPU. memcpy also handles unaligned Rust byte slices.
static bool pack(id<MTLDevice> device, SokolMetal *model, const uint8_t *bytes, size_t length,
                 char *error, size_t capacity) {
    size_t cursor = 32;
    for (unsigned i = 0; i < Layers; ++i) {
        Layer l = network[i];
        unsigned channels = i == Layers - 1 ? Classes : l.cout;
        unsigned k = l.kw * l.kh * l.cin;
        size_t size = (size_t)channels * (k + 1) * sizeof(float);
        if (length < cursor + size) return fail(error, capacity, @"Truncated Sokol weights");
        size_t packedSize = l.cout * (k * sizeof(_Float16) + sizeof(float));
        id<MTLBuffer> buffer = [device newBufferWithLength:packedSize options:MTLResourceStorageModeShared];
        _Float16 *dest = buffer.contents;
        if (!dest) return fail(error, capacity, @"Metal weight allocation failed");
        if (channels != l.cout) memset(dest, 0, packedSize);
        float *bias = (float *)(dest + l.cout * k);
        for (unsigned o = 0; o < channels; ++o) {
            memcpy(&bias[o], bytes + cursor + (channels * k + o) * sizeof(float), sizeof(float));
            for (unsigned j = 0; j < k; ++j) {
                float value;
                memcpy(&value, bytes + cursor + (o * k + j) * sizeof(float), sizeof(float));
                if (!isfinite(value) || fabsf(value) > 65504.f)
                    return fail(error, capacity, @"Weight outside the Metal FP16 range");
                dest[j * l.cout + o] = (_Float16)value;
            }
        }
        model->weights[i] = buffer;
        cursor += size;
    }
    return cursor == length || fail(error, capacity, @"Unexpected trailing Sokol weights");
}

void *sokol_metal_open(const uint8_t *bytes, size_t length, const uint8_t *source,
                       size_t sourceSize, char *error, size_t capacity) {
    @autoreleasepool {
        @try {
            id<MTLDevice> device = nil;
            MTLCompileOptions *options = [MTLCompileOptions new];
            if (@available(macOS 11.0, *)) {
                // This is a compute-only workload. Enumerating eligible devices
                // also avoids the cost of choosing the system's display GPU.
                for (id<MTLDevice> gpu in MTLCopyAllDevices()) {
                    if (gpu.hasUnifiedMemory && [gpu supportsFamily:MTLGPUFamilyApple7]) {
                        device = gpu;
                        break;
                    }
                }
                if (!device) {
                    fail(error, capacity, @"Metal OCR requires an Apple family 7 or newer GPU");
                    return NULL;
                }
                options.languageVersion = MTLLanguageVersion2_3;
                options.preprocessorMacros = @{@"SOKOL_CLASSES": @(Classes)};
            } else {
                fail(error, capacity, @"Metal OCR requires macOS 11 or later");
                return NULL;
            }

            NSString *text = [[NSString alloc] initWithBytes:source length:sourceSize
                                                    encoding:NSUTF8StringEncoding];
            NSError *err = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:text options:options error:&err];
            if (!library) {
                fail(error, capacity, err.localizedDescription);
                return NULL;
            }
            SokolMetal *model = [SokolMetal new];
            model->stem = pipeline(device, library, @"stem", error, capacity);
            model->conv16x32 = pipeline(device, library, @"conv16x32", error, capacity);
            model->conv8x16 = pipeline(device, library, @"conv8x16", error, capacity);
            model->classify = pipeline(device, library, @"classify", error, capacity);
            if (!model->stem || !model->conv16x32 || !model->conv8x16 || !model->classify)
                return NULL;
            if (!pack(device, model, bytes, length, error, capacity)) return NULL;

            // Alternating outputs preserve the input to each residual pair.
            // The first two layers peak at 16 x (W/2 + two border pixels) x 32.
            model->queue = [device newCommandQueue];
            model->input = [device newBufferWithLength:MaxBatch * 32 * MaxWidth * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            model->output = [device newBufferWithLength:MaxBatch * (MaxWidth / 4) * Classes * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            size_t mapSize = MaxBatch * 16 * 32 * (MaxWidth / 2 + 2) * sizeof(_Float16);
            for (unsigned i = 0; i < 2; ++i)
                model->features[i] = [device newBufferWithLength:mapSize options:MTLResourceStorageModePrivate];
            if (!model->queue || !model->input || !model->output ||
                !model->features[0] || !model->features[1]) {
                fail(error, capacity, @"Metal execution buffer allocation failed");
                return NULL;
            }
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            fail(error, capacity, exception.reason);
            return NULL;
        }
    }
}

void sokol_metal_close(void *handle) {
    @autoreleasepool {
        __unused SokolMetal *model = (__bridge_transfer SokolMetal *)handle;
    }
}

// One command buffer and a serial compute encoder cover the full network.
// Rust holds the per-model lock across encoding, GPU execution and readback.
bool sokol_metal_predict(void *handle, const float *image, size_t batch, size_t width,
                         float *logits, char *error, size_t capacity) {
    @autoreleasepool {
        if (!batch || batch > MaxBatch || !width || width > MaxWidth || width % 4)
            return fail(error, capacity, @"Unsupported Metal OCR image shape");
        size_t inputSize = batch * width * 32 * sizeof(float);
        size_t outputSize = batch * (width / 4) * Classes * sizeof(float);
        void *pixels = NULL, *scores = NULL;
        @try {
            SokolMetal *model = (__bridge SokolMetal *)handle;
            id<MTLCommandBuffer> commands = [model->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
            if (!enc) return fail(error, capacity, @"Metal command encoder unavailable");
            uint32_t w = (uint32_t)width, h = 32, pitch = w;
            for (unsigned i = 0; i < Layers; ++i) {
                Layer l = network[i];
                uint32_t prevH = h, prevPitch = pitch;
                w /= l.sx;
                h = l.kh == 2 ? 1 : h / l.sy;
                // The stride-2 layer reads 32 pixels per 16-pixel output tile.
                pitch = (((w + 31) & ~31u) + 2) * l.cout;
                Geometry g = {l.cin, l.cout, l.kw, l.kh, l.sx, l.sy, w, h,
                              prevH, prevPitch, pitch, l.residual};
                bool last = i == Layers - 1;
                id<MTLBuffer> src = i == 0 ? model->input : model->features[(i + 1) % 2];
                id<MTLBuffer> dst = last ? model->output : model->features[i % 2];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:model->weights[i] offset:0 atIndex:1];
                [enc setBuffer:dst offset:0 atIndex:2];
                [enc setBytes:&g length:sizeof(g) atIndex:3];
                if (i == 0) {
                    [enc setComputePipelineState:model->stem];
                    [enc dispatchThreads:MTLSizeMake(w * 8, h * batch, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    // Smaller tiles provide more parallel work on short lines.
                    bool small = last || batch * w * h <= 128;
                    unsigned tx = small ? 8 : 16, tc = small ? 16 : 32;
                    [enc setComputePipelineState:last ? model->classify :
                                                 small ? model->conv8x16 : model->conv16x32];
                    [enc dispatchThreadgroups:MTLSizeMake((w + tx - 1) / tx, h * batch, l.cout / tc)
                       threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            [enc endEncoding];
            pixels = model->input.contents;
            scores = model->output.contents;
            if (!pixels || !scores) return fail(error, capacity, @"Metal shared memory unavailable");
            memcpy(pixels, image, inputSize);
            [commands commit];
            [commands waitUntilCompleted];
            if (commands.status != MTLCommandBufferStatusCompleted)
                return fail(error, capacity, commands.error.localizedDescription);
            memcpy(logits, scores, outputSize);
            return true;
        } @catch (NSException *exception) {
            return fail(error, capacity, exception.reason);
        } @finally {
            // Reuse storage without retaining raw line images or logits.
            if (pixels) memset(pixels, 0, inputSize);
            if (scores) memset(scores, 0, outputSize);
        }
    }
}
