// Apple silicon, one Sokol script or orientation classifier at a time.
// All convolutions stay in streaming mode. Only the six 64-channel
// feature vectors per strip return to Rust for pooling and classification.
#include <algorithm>
#include <arm_sme.h>
#include <cstdint>

namespace {
struct Shape {
    int in, out;
};
constexpr Shape stages[] = {{1, 16}, {16, 24}, {24, 32}, {32, 48}, {48, 64}};
constexpr Shape survey[] = {{1, 16}, {16, 24}, {24, 32}, {32, 64}};
template<bool Compact>
constexpr int depth = Compact ? 4 : 5;
template<bool Compact>
constexpr Shape shape(int i) { return Compact ? survey[i] : stages[i]; }

constexpr int padded(int n) { return (n + 15) / 16 * 16; }
constexpr int pitch(int n) { return padded(n + 2); }

template<bool Compact>
constexpr int count(bool packed) {
    int total = 0;
    for (int i = 0; i < depth<Compact>; ++i) {
        const auto c = shape<Compact>(i);
        total += 9 * c.in * (packed ? padded(c.out) : c.out);
        if (!packed) total += c.out;
    }
    return total;
}
static_assert(count<false>(false) == 52168);
static_assert(count<true>(false) == 29080);

struct Layer {
    int offset;
    float bias[64];
};

// Interleave the output channels without changing the order of the dot
// products. Static storage is read-only after the first call for each head.
template<bool Compact>
struct Router {
    float packed[count<Compact>(true)];
    Layer layers[depth<Compact>];

    explicit Router(const float *params) noexcept {
        int offset = 0;
        for (int i = 0; i < depth<Compact>; ++i) {
            const auto c = shape<Compact>(i);
            Layer &l = layers[i];
            l.offset = offset;
            const int k = c.in * 9;
            for (int t = 0; t < k; ++t) {
                for (int j = 0; j < c.out; ++j) packed[offset++] = params[k * j + t];
                for (int j = c.out; j < padded(c.out); ++j) packed[offset++] = 0;
            }
            params += k * c.out;
            std::copy_n(params, c.out, l.bias);
            params += c.out;
        }
    }
};

const Router<false> &network(const float *weights, int classes) {
    if (classes == 8) {
        static const Router<false> script(weights);
        return script;
    }
    static const Router<false> orientation(weights);
    return orientation;
}

#define STREAM __arm_streaming __arm_inout("za")
#define INLINE __attribute__((always_inline)) inline

// Rows are channel-major with one zero pixel on each edge. A pair
// deinterleave selects every second input for stride-two convolutions.
template<int Step>
INLINE svfloat32_t fetch(const float *p, svbool_t active) STREAM {
    if constexpr (Step == 1) return svld1_f32(active, p);
    return svget2_f32(svld2_f32(active, p), 0);
}

template<int Tile, int Channels>
INLINE void store(float *out, int spacing, const float *bias, svbool_t active) STREAM {
    auto p = svptrue_b32();
    #pragma clang loop unroll(disable)
    for (int k = 0; k < Channels; k += 4) {
        auto four = svread_ver_za32_f32_vg4(Tile, k);
        auto a = svadd_n_f32_x(p, svget4_f32(four, 0), bias[k]);
        auto b = svadd_n_f32_x(p, svget4_f32(four, 1), bias[k + 1]);
        auto c = svadd_n_f32_x(p, svget4_f32(four, 2), bias[k + 2]);
        auto d = svadd_n_f32_x(p, svget4_f32(four, 3), bias[k + 3]);
        svst1_f32(active, out + (k + 0) * spacing, svmax_n_f32_x(p, a, 0));
        svst1_f32(active, out + (k + 1) * spacing, svmax_n_f32_x(p, b, 0));
        svst1_f32(active, out + (k + 2) * spacing, svmax_n_f32_x(p, c, 0));
        svst1_f32(active, out + (k + 3) * spacing, svmax_n_f32_x(p, d, 0));
    }
}

// Read the last layer horizontally to return to the original NHWC layout.
template<int Tile>
INLINE void finish(float *out, const float *bias) STREAM {
    auto p = svptrue_b32();
    auto add = svld1_f32(p, bias);
    for (int k = 0; k < 6; ++k) {
        auto v = svread_hor_za32_f32_m(svdup_f32(0), p, Tile, k);
        svst1_f32(p, out + k * 64, svmax_n_f32_x(p, svadd_f32_x(p, v, add), 0));
    }
}

// First layer. One input row supplies all 48 positions. The left taps are
// the right taps shifted by one, with a zero at the image boundary.
template<bool Compact>
INLINE void first(const Router<Compact> &net, const float *input, float *dst) STREAM {
    constexpr int skip = pitch(48);
    auto p = svptrue_b32();
    auto zero = svdup_f32(0.f);
    auto &l = net.layers[0];
    for (int y = 0; y < 8; ++y) {
        auto *output = dst + y * skip * 16;
        svzero_za();
        for (int ky = 0; ky < 3; ++ky) {
            int iy = y * 2 + ky - 1;
            if (iy < 0) continue;
            const auto *pixels = input + iy * 96;
            auto p0 = svld2_f32(p, pixels);
            auto p1 = svld2_f32(p, pixels + 32);
            auto p2 = svld2_f32(p, pixels + 64);
            auto r0 = svget2_f32(p0, 1);
            auto r1 = svget2_f32(p1, 1);
            auto r2 = svget2_f32(p2, 1);
            auto *weights = net.packed + ky * 3 * 16;
            auto left = svld1_f32(p, weights);
            auto mid = svld1_f32(p, weights + 16);
            auto right = svld1_f32(p, weights + 32);
            svmopa_za32_f32_m(0, p, p, svext_f32(zero, r0, 15), left);
            svmopa_za32_f32_m(1, p, p, svext_f32(r0, r1, 15), left);
            svmopa_za32_f32_m(2, p, p, svext_f32(r1, r2, 15), left);
            svmopa_za32_f32_m(0, p, p, svget2_f32(p0, 0), mid);
            svmopa_za32_f32_m(1, p, p, svget2_f32(p1, 0), mid);
            svmopa_za32_f32_m(2, p, p, svget2_f32(p2, 0), mid);
            svmopa_za32_f32_m(0, p, p, r0, right);
            svmopa_za32_f32_m(1, p, p, r1, right);
            svmopa_za32_f32_m(2, p, p, r2, right);
        }
        for (int j = 0; j < 16; ++j) output[j * skip] = output[j * skip + 49] = 0;
        store<0, 16>(output + 1, skip, l.bias, p);
        store<1, 16>(output + 17, skip, l.bias, p);
        store<2, 16>(output + 33, skip, l.bias, p);
    }
}

// Each convolution row fits one ZA tile group. The first pair forms
// 32 x 32 blocks and the last pair 16 x 64. Mask off unused positions.
template<int H, int W, int Step, int Index, bool Compact>
INLINE void conv(const Router<Compact> &net, const float *input, float *dst) STREAM {
    constexpr auto c = shape<Compact>(Index);
    constexpr int ci = c.in, co = c.out;
    constexpr bool last = Index + 1 == depth<Compact>;
    constexpr int width = W / Step, channels = padded(co);
    constexpr int src_pitch = pitch(W), out_pitch = pitch(width);
    auto p = svptrue_b32();
    const auto &l = net.layers[Index];
    const auto *weights = net.packed + l.offset;
    auto first = svwhilelt_b32(uint32_t{0}, uint32_t{width});
    auto second = svwhilelt_b32(uint32_t{16}, uint32_t{width});
    for (int y = 0; y < H / Step; ++y) {
        float *output = dst + y * out_pitch * co;
        if constexpr (!last) {
            for (int j = 0; j < co; ++j) {
                output[j * out_pitch] = output[j * out_pitch + width + 1] = 0;
            }
        }
        svzero_za();
        for (int ky = 0; ky < 3; ++ky) {
            int row = y * Step + ky - 1;
            if (row < 0 || row >= H) continue;
            for (int kx = 0; kx < 3; ++kx) {
                const float *w = weights + (ky * 3 + kx) * ci * channels;
                const float *src = input + row * ci * src_pitch + kx;
                #pragma clang loop unroll_count(2)
                for (int i = 0; i < ci; ++i) {
                    auto *pixels = src + i * src_pitch;
                    auto *kernel = w + i * channels;
                    auto a = fetch<Step>(pixels, first);
                    auto u = svld1_f32(p, kernel);
                    auto v = svld1_f32(p, kernel + 16);
                    svmopa_za32_f32_m(0, p, p, a, u);
                    svmopa_za32_f32_m(1, p, p, a, v);
                    if constexpr (width > 16) {
                        auto b = fetch<Step>(pixels + 16 * Step, second);
                        svmopa_za32_f32_m(2, p, p, b, u);
                        svmopa_za32_f32_m(3, p, p, b, v);
                    } else if constexpr (channels > 32) {
                        svmopa_za32_f32_m(2, p, p, a, svld1_f32(p, kernel + 32));
                        if constexpr (channels == 64) {
                            svmopa_za32_f32_m(3, p, p, a, svld1_f32(p, kernel + 48));
                        }
                    }
                }
            }
        }
        if constexpr (last) {
            finish<0>(output, l.bias);
            finish<1>(output + 16, l.bias + 16);
            finish<2>(output + 32, l.bias + 32);
            finish<3>(output + 48, l.bias + 48);
        } else {
            auto *v = output + 1;
            store<0, 16>(v, out_pitch, l.bias, first);
            store<1, co == 24 ? 8 : 16>(v + 16 * out_pitch, out_pitch, l.bias + 16, first);
            if constexpr (width > 16) {
                store<2, 16>(v + 16, out_pitch, l.bias, second);
                store<3, co - 16>(v + 16 + 16 * out_pitch, out_pitch, l.bias + 16, second);
            } else if constexpr (channels > 32) {
                store<2, 16>(v + 32 * out_pitch, out_pitch, l.bias + 32, first);
            }
        }
    }
}

template<bool Compact>
__arm_new("za") __arm_locally_streaming
bool run(const Router<Compact> &net, const float *in, int batch, float *out, float *a, float *b) {
    if (svcntw() != 16) return false;
    for (int i = 0; i < batch; ++i) {
        first(net, in + i * 16 * 96, b);
        conv<8, 48, 2, 1>(net, b, a);
        if constexpr (Compact) {
            conv<4, 24, 2, 2>(net, a, b);
            conv<2, 12, 2, 3>(net, b, out + i * 6 * 64);
        } else {
            conv<4, 24, 1, 2>(net, a, b);
            conv<4, 24, 2, 3>(net, b, a);
            conv<2, 12, 2, 4>(net, a, out + i * 6 * 64);
        }
    }
    return true;
}
} // namespace

// Called only after checking FEAT_SME2. Each invocation owns both workspaces.
extern "C" bool sokol_router_sme(const float *weights, int classes, const float *input,
                                 float *output, int batch, bool compact) noexcept {
    if (__builtin_available(macOS 15.0, *)) {
        alignas(64) float a[24 * 4 * pitch(24)], b[16 * 8 * pitch(48)];
        if (compact) {
            static const Router<true> short_model(weights);
            return run(short_model, input, batch, output, a, b);
        }
        return run(network(weights, classes), input, batch, output, a, b);
    }
    return false;
}
