// include/basalt/models/qwen4exp/kernels/kv_q4.hpp - 4-bit KV storage for the QSA layers:
//   1. `--kv q4_0`: ggml q4_0 (32 values per block: fp16 scale + 16 B codes = 144 B/head) after 256-pt Walsh-Hadamard.
//   2. `--kv nvfp4`: native unrotated NVFP4 (16 values per micro-block: 128 B E2M1 codes + 16 B FP8 E4M3 scales =
//      144 B/head, 576 B/cell across 2 KV heads x {K, V}), matching Qwen4's NVFP4 KV training domain.
//
// Because both formats occupy 144 B per 256-dim head row (9 x 16 B), NVFP4 shares the exact page/slot/streaming/arena
// footprint of Q4_0 while eliminating Walsh-Hadamard launches (`kv_rot = false` by default) and unlocking fused
// gated attention merge + inline q8_1 quantization in `qsa_dec_attn`.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_idx_fp8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif

namespace basalt::kernels {

inline constexpr int QK4_0 = 32;
inline constexpr int QK_NVFP4_KV = 16;

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;             // scale (fp16 bits)
    uint8_t qs[QK4_0 / 2];  // 32 4-bit codes: element j in the low nibble of qs[j], j + 16 in the high one
};
#pragma pack(pop)

static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

/// One 256-dim head row in NVFP4: 128 packed E2M1 code bytes (element 2j in qs[j] low nibble, 2j+1 in high nibble)
/// followed by 16 FP8 E4M3 micro-block scale bytes (d[g] scales elements [16g .. 16g+15]).
struct alignas(16) row_nvfp4_256 {
    uint8_t qs[128];
    uint8_t d[16];
};
static_assert(sizeof(row_nvfp4_256) == 144, "row_nvfp4_256 must be 144 bytes");

/// Bytes per cell and KV head: 8 blocks of 32 for head_dim 256 -> 144.
#ifdef __CUDACC__
#define BASALT_KV_Q4_HD __host__ __device__
#else
#define BASALT_KV_Q4_HD
#endif
BASALT_KV_Q4_HD constexpr uint64_t kv_q4_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / QK4_0) * sizeof(block_q4_0);
}
BASALT_KV_Q4_HD constexpr uint64_t kv_nvfp4_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / 2) + (uint64_t) (head_dim / QK_NVFP4_KV);
}

/// Bytes per cell (one token, one layer): K and V of every KV head (576 B for n_head_kv=2, head_dim=256).
inline uint64_t kv_q4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_q4_bytes_per_head((int) s.head_dim) * 2;
}
inline uint64_t kv_nvfp4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_nvfp4_bytes_per_head((int) s.head_dim) * 2;
}

// Host IEEE reference codec for row_nvfp4_256 (ties-to-even E2M1 + E4M3 micro-block scale with 6 * 2^-9 floor).
inline uint8_t host_f32_to_e2m1_rn(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint8_t sign = (uint8_t) ((u >> 28) & 0x08u);
    const float a = std::fabs(v);
    uint8_t m = 0;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return (uint8_t) (sign | m);
}

inline float host_e2m1_to_f32(uint8_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kMag[c & 0x07u];
    return (c & 0x08u) ? -mag : mag;
}

/// Lossless 2^4 (16x) exponent bias for NVFP4 V micro-block scales (`BASALT_NVFP4_VBIAS=0` opts out).
/// Lifts unnormed small `|V| in [0.0059, 0.09375)` out of E4M3 subnormals into full 3-bit mantissa precision while
/// keeping `|V| <= 168.0` unclipped, and decodes in 0 extra instructions via FP16 multiplier `0x6400` (2^10) vs K's `0x7400` (2^14).
inline bool kv_nvfp4_v_bias_enabled() {
    static const bool on = [] {
        if (const char* e = std::getenv("BASALT_NVFP4_VBIAS")) {
            if (*e != '\0') return std::atoi(e) != 0;
        }
        return true;
    }();
    return on;
}
inline constexpr uint16_t kNvfp4DecodeMulK = 0x7400u;       // 16384.0 in IEEE FP16 (unbiased 1x)
inline constexpr uint16_t kNvfp4DecodeMulVBias = 0x6400u;   //  1024.0 in IEEE FP16 (1/16x V-bias)
inline float kv_nvfp4_v_enc_mul(bool v_bias = kv_nvfp4_v_bias_enabled()) { return v_bias ? 16.0f : 1.0f; }
inline float kv_nvfp4_v_dec_mul(bool v_bias = kv_nvfp4_v_bias_enabled()) { return v_bias ? 0.0625f : 1.0f; }
inline uint16_t kv_nvfp4_v_h16_mul(bool v_bias = kv_nvfp4_v_bias_enabled()) {
    return v_bias ? kNvfp4DecodeMulVBias : kNvfp4DecodeMulK;
}

inline void host_quantize_row_nvfp4_256(const float* src256, row_nvfp4_256& dst, float enc_mul = 1.0f) {
    constexpr float kFloor = 6.0f * 0.001953125f;   // 6 * 2^-9 keeps an all-zero group's scale finite and nonzero
    for (int g = 0; g < 16; ++g) {
        float clean[16];
        float amax = kFloor;
        for (int i = 0; i < 16; ++i) {
            const float raw = src256[g * 16 + i];
            const float v = std::isfinite(raw) ? (raw * enc_mul) : 0.0f;
            clean[i] = v;
            const float a = std::fabs(v);
            if (a > amax) amax = a;
        }
        const uint8_t sc_b = host_f32_to_e4m3_rn_sat(amax / 6.0f);
        const float sc = host_e4m3_to_f32(sc_b);
        dst.d[g] = sc_b;
        for (int j = 0; j < 8; ++j) {
            const float x0 = std::fmin(std::fmax(clean[2 * j] / sc, -6.0f), 6.0f);
            const float x1 = std::fmin(std::fmax(clean[2 * j + 1] / sc, -6.0f), 6.0f);
            const uint8_t c0 = host_f32_to_e2m1_rn(x0);
            const uint8_t c1 = host_f32_to_e2m1_rn(x1);
            dst.qs[g * 8 + j] = (uint8_t) (c0 | (c1 << 4));
        }
    }
}

inline void host_dequantize_row_nvfp4_256(const row_nvfp4_256& src, float* dst256, float dec_mul = 1.0f) {
    for (int g = 0; g < 16; ++g) {
        const float sc = host_e4m3_to_f32(src.d[g]) * dec_mul;
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = src.qs[g * 8 + j];
            dst256[g * 16 + 2 * j] = host_e2m1_to_f32(b & 0x0fu) * sc;
            dst256[g * 16 + 2 * j + 1] = host_e2m1_to_f32(b >> 4) * sc;
        }
    }
}

#ifdef __CUDACC__
// IEEE-exact NVFP4 device helpers (identical results with or without --use_fast_math).
__device__ __forceinline__ float nvfp4_abs_ieee(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7fffffffu);
}

__device__ __forceinline__ uint8_t nvfp4_e2m1_code_ieee(float v) {
    const float a = nvfp4_abs_ieee(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return (uint8_t) (m | ((__float_as_uint(v) >> 31) << 3));
}

__device__ __forceinline__ uint8_t nvfp4_group_scale_ieee(float amax) {
    constexpr float kFloor = 6.0f * 0.001953125f;
    const float clamped = amax > kFloor ? amax : kFloor;
    return (uint8_t) __nv_cvt_float_to_fp8(__fdiv_rn(clamped, 6.0f), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float nvfp4_e4m3_val(uint8_t q) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3)));
}

__device__ __forceinline__ uint8_t nvfp4_group_code_ieee(float v, float s) {
    float q = __fdiv_rn(v, s);
    if (q > 6.0f) q = 6.0f;
    if (q < -6.0f) q = -6.0f;
    return nvfp4_e2m1_code_ieee(q);
}

// Decode two packed E2M1 nibbles (`packed_byte` low = even dim, high = odd dim) with E4M3 scale byte `sc_b`.
// Every E2M1 * E4M3 product (both `0x7400u` = 1x and `0x6400u` = 1/16x V-bias) is 0-ULP normal bit-exact in IEEE FP16.
__device__ __forceinline__ __half2 nvfp4_decode2_h2(uint8_t packed_byte, uint8_t sc_b, uint16_t h16_mul = kNvfp4DecodeMulK) {
    const __half_raw sh = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sc_b, __NV_E4M3);
    const unsigned sh_u = (unsigned) sh.x;
    const unsigned sc_h2 = sh_u | (sh_u << 16);
    const __half2 kmul = __half2half2(__ushort_as_half(h16_mul));
    const __half2 sc = *reinterpret_cast<const __half2*>(&sc_h2);
    const uint32_t b = (uint32_t) packed_byte;
    const uint32_t h14 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                         ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
    return __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h14), kmul), sc);
}

__device__ __forceinline__ void nvfp4_decode2_f32(uint8_t packed_byte, uint8_t sc_b, float& v0, float& v1,
                                                  uint16_t h16_mul = kNvfp4DecodeMulK) {
    const float2 f = __half22float2(nvfp4_decode2_h2(packed_byte, sc_b, h16_mul));
    v0 = f.x;
    v1 = f.y;
}

// Vectorized 8-element decode (`codes` = 4 packed bytes = 8 E2M1 values sharing `sc_b`) -> exact `uint4` (8 x __half).
__device__ __forceinline__ uint4 nvfp4_decode8_h2(uint32_t codes, uint8_t sc_b, uint16_t h16_mul = kNvfp4DecodeMulK) {
    const __half_raw sh = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sc_b, __NV_E4M3);
    const unsigned sh_u = (unsigned) sh.x;
    const unsigned sc_h2 = sh_u | (sh_u << 16);
    const __half2 kmul = __half2half2(__ushort_as_half(h16_mul));
    const __half2 sc = *reinterpret_cast<const __half2*>(&sc_h2);
    uint32_t r[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t b = (codes >> (8 * e)) & 0xffu;
        const uint32_t h14 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                             ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
        const __half2 hv = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h14), kmul), sc);
        r[e] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}

__device__ __forceinline__ void nvfp4_decode8_f32(uint32_t codes, uint8_t sc_b, float* out,
                                                  uint16_t h16_mul = kNvfp4DecodeMulK) {
    const uint4 h = nvfp4_decode8_h2(codes, sc_b, h16_mul);
    const uint32_t w[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
        out[2 * e] = f.x;
        out[2 * e + 1] = f.y;
    }
}
#endif

/// Orthonormal Fast Walsh-Hadamard Transform of rows of 256 floats (scale 1/16): its own inverse.
void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream);
inline void fwht256_inplace_cuda(float* data, int64_t n_rows, void* stream) { fwht256_cuda(data, data, n_rows, stream); }

/// Append the (already rotated) Q4_0 cell at step[kStepPos]. With a host copy (KV streaming) it is written there too,
/// and to VRAM only if its block is resident.
void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host = nullptr);

/// The prompt path (Q4_0): T consecutive (rotated) cells from pos0, K/V [T, n_head_kv, 256]; also into `stage`.
void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                  const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] Q4_0 cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (still rotated).
void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream);

/// Append one NVFP4 cell (`row_nvfp4_256`, 144 B/head) at step[kStepPos], writing `host` when streaming is active.
void kv_append_nvfp4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host = nullptr);

/// Batched prompt NVFP4 append: T consecutive cells from pos0, K/V [T, n_head_kv, 256]; also into `host` and `stage`.
void kv_append_nvfp4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                     const float* V, const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                     const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] NVFP4 cells named by `ids` losslessly into FP16 scratch [id][kv_head][head_dim].
void kv_gather_nvfp4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                          const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                          uint16_t* v_scratch, void* stream);

}  // namespace basalt::kernels
