#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Mirrors Geometry in metal.m. Feature maps are NHWC with one zero pixel on
// either side and extra row padding so a full SIMD tile can always be loaded.
struct Geometry {
    uint cin, cout, kw, kh, sx, sy;
    uint width, height, inHeight, inPitch, outPitch, residual;
};

// The only single-channel layer. Eight lanes share the same 3x3 image patch.
kernel void stem(device const float *image [[buffer(0)]],
                 device const half4 *weights [[buffer(1)]],
                 device half4 *out [[buffer(2)]],
                 constant Geometry &g [[buffer(3)]],
                 uint2 id [[thread_position_in_grid]]) {
    uint x = id.x / 8, ch = id.x % 8;
    uint b = id.y / 16, y = id.y % 16;
    float4 v = ((device const float4 *)(weights + 9 * 8))[ch];
    for (uint ky = 0; ky != 3; ++ky) {
        uint iy = y * 2 + ky - 1;
        if (iy >= 32) continue;
        for (uint kx = 0; kx != 3; ++kx) {
            uint ix = x * 2 + kx - 1;
            if (ix >= g.inPitch) continue;
            v += image[(b * 32 + iy) * g.inPitch + ix] * float4(weights[(ky * 3 + kx) * 8 + ch]);
        }
    }
    out += id.y * (g.outPitch / 4) + ch;
    out[(x + 1) * 8] = half4(max(v, 0.f));
    if (x == 0) {
        out[0] = 0;
        out[(g.width + 1) * 8] = 0;
    }
}

// One SIMD group computes M adjacent pixels by N output channels. Consecutive
// (kernel x, input channel) values already form a matrix in NHWC storage.
// Each kernel row is thus a GEMM with no im2col buffer. Accumulate in FP32.
template <uint M, uint N>
inline void convolve(device const half *in, device const half *weights,
                     constant Geometry &g, uint3 tile, threadgroup float *sum) {
    simdgroup_float8x8 acc[M / 8][N / 8];
    for (uint i = 0; i < M / 8; ++i)
        for (uint j = 0; j < N / 8; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    uint batch = tile.y / g.height;
    uint outY = tile.y % g.height;
    uint inX = tile.x * M * g.sx + (g.kw == 1);
    uint step = g.sx * g.cin;
    uint kRow = g.kw * g.cin;
    for (uint ky = 0; ky < g.kh; ++ky) {
        uint iy = outY * g.sy + ky - (g.kh == 3);
        if (iy >= g.inHeight) continue;
        device const half *a = in + (batch * g.inHeight + iy) * g.inPitch + inX * g.cin;
        device const half *b = weights + ky * kRow * g.cout + tile.z * N;
        // All post-stem channel counts are multiples of 32. Group four
        // matrix operations so the compiler can overlap loads and arithmetic.
        for (uint base = 0; base < kRow; base += 32) {
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                uint k = base + q * 8;
                simdgroup_half8x8 x[M / 8], w[N / 8];
                for (uint i = 0; i < M / 8; ++i)
                    simdgroup_load(x[i], a + k + i * 8 * step, step);
                for (uint j = 0; j < N / 8; ++j)
                    simdgroup_load(w[j], b + k * g.cout + j * 8, g.cout);
                for (uint i = 0; i < M / 8; ++i)
                    for (uint j = 0; j < N / 8; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], x[i], w[j], acc[i][j]);
            }
        }
    }
    for (uint i = 0; i < M / 8; ++i)
        for (uint j = 0; j < N / 8; ++j)
            simdgroup_store(acc[i][j], sum + i * 8 * N + j * 8, N);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Use the documented SIMD-group store and a shared tile for the epilogue.
// The lane-to-matrix-element mapping is unspecified by Metal.
template <uint M, uint N>
inline void feature(device const half *in, device const half *weights, device half4 *out,
                    constant Geometry &g, uint3 tile, uint lane, threadgroup float4 *sum) {
    convolve<M, N>(in, weights, g, tile, (threadgroup float *)sum);
    uint ch = tile.z * (N / 4) + lane % (N / 4);
    uint row = tile.y * (g.outPitch / 4) + ch;
    uint stride = g.cout / 4;
    device const float4 *bias = (device const float4 *)(weights + g.kh * g.kw * g.cin * g.cout);
    for (uint t = 0; t < M * N / 4; t += 32) {
        uint x = tile.x * M + (t + lane) / (N / 4);
        if (x < g.width) {
            uint pos = row + (x + 1) * stride;
            float4 v = sum[t + lane] + bias[ch];
            // Every lane owns disjoint output elements. The previous contents
            // of a residual destination are the input from two layers ago.
            if (g.residual) v += float4(out[pos]);
            out[pos] = half4(max(v, 0.f));
        }
    }
    if (tile.x == 0 && lane < N / 4) {
        out[row] = 0;
        out[row + (g.width + 1) * stride] = 0;
    }
}

kernel void conv16x32(device const half *in [[buffer(0)]],
                      device const half *weights [[buffer(1)]],
                      device half4 *out [[buffer(2)]],
                      constant Geometry &g [[buffer(3)]],
                      uint3 tile [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sum[16 * 32 / 4];
    feature<16, 32>(in, weights, out, g, tile, lane, sum);
}

kernel void conv8x16(device const half *in [[buffer(0)]],
                     device const half *weights [[buffer(1)]],
                     device half4 *out [[buffer(2)]],
                     constant Geometry &g [[buffer(3)]],
                     uint3 tile [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 sum[8 * 16 / 4];
    feature<8, 16>(in, weights, out, g, tile, lane, sum);
}

kernel void classify(device const half *in [[buffer(0)]],
                     device const half *weights [[buffer(1)]],
                     device float *out [[buffer(2)]],
                     constant Geometry &g [[buffer(3)]],
                     uint3 tile [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sum[8 * 16];
    convolve<8, 16>(in, weights, g, tile, sum);
    uint ch = tile.z * 16 + lane % 16;
    if (ch >= SOKOL_CLASSES) return;
    float bias = ((device const float *)(weights + g.cin * g.cout))[ch];
    for (uint t = 0; t < 8 * 16; t += 32) {
        uint x = tile.x * 8 + (t + lane) / 16;
        if (x < g.width)
            out[(tile.y * g.width + x) * SOKOL_CLASSES + ch] = sum[t + lane] + bias;
    }
}
