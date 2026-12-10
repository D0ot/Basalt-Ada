// include/basalt/models/qwen4exp/kernels/qsa_idx_fp8.hpp - FP8 E4M3 storage for QSA sparse-indexer pooled block keys
// (`--qsa-idx fp8` or `BASALT_QSA_IDX_FP8=1`; `--qsa-idx auto` defaults to lossless `fp32` so BF16 Tensor Core prompt scoring stays active).
//
// Each completed 4-token indexer block has a 128-dim normed & IMRoPE-rotated key (`st.idx_pooled`).
// Storing it in FP32 takes 512 B/block (128 B/cell = 1.25 GiB across 10 QSA layers at 1M context).
// Because dims [0..63] are IMRoPE-rotated while dims [64..127] carry unrotated `indexer.k_norm` channel weights,
// `QsaIdxFp8Row` partitions the 128 channels into four 32-channel sub-blocks (one CUDA warp per sub-block on write,
// 8 lanes x 4 dims per sub-block on read), each with its own IEEE FP32 scale `amax_32 / 448.0f`:
//   - 128 B FP8 E4M3 codes (`qs[0..127]`, 16-byte aligned)
//   -  16 B FP32 sub-block scales (`scale[0..3]`, 16-byte aligned at +128)
//   = 144 B/block (36 B/cell, 3.56x smaller than FP32: saves 460 MiB resident VRAM at 512K and 920 MiB at 1M,
//     while keeping every row 16-byte aligned and page-synchronous with KvArena, multi-GPU splits, and snapshots).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif

namespace basalt::kernels {

inline constexpr int kQsaIdxFp8Dim = 128;
inline constexpr int kQsaIdxFp8Group = 32;
inline constexpr int kQsaIdxFp8Groups = kQsaIdxFp8Dim / kQsaIdxFp8Group;   // 4

struct alignas(16) QsaIdxFp8Row {
    uint8_t qs[kQsaIdxFp8Dim];        // 128 FP8 E4M3 codes
    float scale[kQsaIdxFp8Groups];    // 4 FP32 scales, one per 32 channels
};
static_assert(sizeof(QsaIdxFp8Row) == 144, "QsaIdxFp8Row must be 144 bytes (16-byte aligned)");

inline constexpr uint64_t kQsaIdxFp8RowBytes = sizeof(QsaIdxFp8Row);

inline uint64_t qsa_idx_pooled_row_bytes(int64_t idx_dim, bool fp8) {
    return (fp8 && idx_dim == kQsaIdxFp8Dim) ? kQsaIdxFp8RowBytes : (uint64_t) idx_dim * sizeof(float);
}

// Host IEEE/OCP FP8 E4M3 (cvt.rn.satfinite.e4m3.f32) reference helpers for parity tests and CPU checks.
inline uint8_t host_f32_to_e4m3_rn_sat(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint8_t sign = (uint8_t) ((u >> 24) & 0x80u);
    const uint32_t au = u & 0x7fffffffu;
    if (au > 0x7f800000u) return (uint8_t) (sign | 0x7fu);   // NaN
    float a = 0.0f;
    std::memcpy(&a, &au, 4);
    if (a >= 448.0f) return (uint8_t) (sign | 0x7eu);        // SATFINITE max (+-448)
    if (a < 0.015625f) {                                     // subnormal region (< 2^-6), step 2^-9
        const double scaled = (double) a * 512.0;
        const double fl = std::floor(scaled);
        const double diff = scaled - fl;
        int m = (int) fl;
        if (diff > 0.5 || (diff == 0.5 && (m & 1) != 0)) ++m;
        return (uint8_t) (sign | (uint8_t) m);               // m == 8 lands on 0x08 (normal 2^-6)
    }
    int exp2 = 0;
    std::frexp(a, &exp2);                                    // a in [2^(exp2-1), 2^exp2), so k = exp2 - 1 in [-6, 8]
    const int k = exp2 - 1;
    int e_fp8 = k + 7;                                       // [1, 15]
    const double scaled = std::ldexp((double) a, 3 - k);     // [8.0, 16.0)
    const double fl = std::floor(scaled);
    const double diff = scaled - fl;
    int q = (int) fl;
    if (diff > 0.5 || (diff == 0.5 && (q & 1) != 0)) ++q;
    if (q == 16) {
        ++e_fp8;
        q = 8;
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && q > 14)) return (uint8_t) (sign | 0x7eu);
    return (uint8_t) (sign | (uint8_t) (e_fp8 << 3) | (uint8_t) (q - 8));
}

inline float host_e4m3_to_f32(uint8_t b) {
    const float s = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0f;
    const int m = b & 0x07;
    if (e == 15 && m == 7) return NAN;
    if (e == 0) return s * ((float) m * (1.0f / 512.0f));
    return s * std::ldexp(1.0f + (float) m * 0.125f, e - 7);
}

inline void host_qsa_idx_fp8_encode(const float* src128, QsaIdxFp8Row& dst) {
    for (int g = 0; g < kQsaIdxFp8Groups; ++g) {
        float clean[kQsaIdxFp8Group];
        float amax = 0.0f;
        for (int i = 0; i < kQsaIdxFp8Group; ++i) {
            const float raw = src128[g * kQsaIdxFp8Group + i];
            const float v = std::isfinite(raw) ? raw : 0.0f;
            clean[i] = v;
            const float a = std::fabs(v);
            if (a > amax) amax = a;
        }
        const float sc = amax > 0.0f ? (amax / 448.0f) : 0.0f;
        dst.scale[g] = sc;
        for (int i = 0; i < kQsaIdxFp8Group; ++i) {
            const float scaled = sc > 0.0f ? (clean[i] / sc) : 0.0f;
            dst.qs[g * kQsaIdxFp8Group + i] = host_f32_to_e4m3_rn_sat(scaled);
        }
    }
}

inline void host_qsa_idx_fp8_decode(const QsaIdxFp8Row& src, float* dst128) {
    for (int g = 0; g < kQsaIdxFp8Groups; ++g) {
        const float sc = src.scale[g];
        for (int i = 0; i < kQsaIdxFp8Group; ++i) {
            dst128[g * kQsaIdxFp8Group + i] = host_e4m3_to_f32(src.qs[g * kQsaIdxFp8Group + i]) * sc;
        }
    }
}

/// Encode one 128-float device key (`idx_dead`) into one 144-byte `QsaIdxFp8Row` on `stream`.
void qsa_idx_fp8_encode_row(const float* src128, void* dst_row, void* stream);

#ifdef __CUDACC__
// IEEE operations without FTZ so fast-math (`qsa_dec_fused.cu`) and default (`native_qsa_indexer.cu`) encode bitwise-identically.
__device__ __forceinline__ float idx_fp8_abs_ieee(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7fffffffu);
}

// Called collectively by threads d in [0, 128) (4 warps = 4 sub-blocks of 32 channels). No shared memory or syncthreads needed.
__device__ __forceinline__ void store_idx_fp8_row(void* pooled_base, std::size_t row_idx, float y, int d) {
    if ((__float_as_uint(y) & 0x7f800000u) == 0x7f800000u) y = 0.0f;
    float amax = idx_fp8_abs_ieee(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, o);
        if (other > amax) amax = other;
    }
    const float sc = amax > 0.0f ? __fdiv_rn(amax, 448.0f) : 0.0f;
    const float scaled = sc > 0.0f ? __fdiv_rn(y, sc) : 0.0f;
    const uint8_t code = (uint8_t) __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    QsaIdxFp8Row* dst = reinterpret_cast<QsaIdxFp8Row*>(pooled_base) + row_idx;
    dst->qs[d] = code;
    if ((d & 31) == 0) dst->scale[d >> 5] = sc;
}

__device__ __forceinline__ float4 decode_idx_fp8_u32(uint32_t packed4, float sc) {
    const __half2_raw lo_raw = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw hi_raw = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed4 >> 16), __NV_E4M3);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&lo_raw));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&hi_raw));
    return make_float4(lo.x * sc, lo.y * sc, hi.x * sc, hi.y * sc);
}

// Lane `lane` in [0, 32) loads its 4 dimensions [4*lane .. 4*lane+3] from row `b`.
__device__ __forceinline__ float4 load_idx_fp8_lane4(const void* pooled_base, int64_t b, int lane) {
    const QsaIdxFp8Row* row = reinterpret_cast<const QsaIdxFp8Row*>(pooled_base) + b;
    const uint32_t packed4 = reinterpret_cast<const uint32_t*>(row->qs)[lane];
    const float sc = row->scale[lane >> 3];
    return decode_idx_fp8_u32(packed4, sc);
}

__device__ __forceinline__ float load_idx_fp8_elem(const void* pooled_base, int64_t b, int d) {
    const QsaIdxFp8Row* row = reinterpret_cast<const QsaIdxFp8Row*>(pooled_base) + b;
    const uint8_t code = row->qs[d];
    const float sc = row->scale[d >> 5];
    const float val = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
    return val * sc;
}
#endif

}  // namespace basalt::kernels
