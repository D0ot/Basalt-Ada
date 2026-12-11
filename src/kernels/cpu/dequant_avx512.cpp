// src/kernels/cpu/dequant_avx512.cpp - AVX-512 + F16C row dequantizers for Q8_0, IQ4_NL, BF16, Q5_0, and Q5_1.
// Bit-for-bit identical to the scalar reference dequantizers in include/basalt/artifact/dequant.hpp.
#include "basalt/kernels/cpu/dequant_simd.hpp"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {
namespace {

alignas(16) constexpr int8_t kIq4NlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline uint16_t u16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t u32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

}  // namespace

void dequant_row_q8_0_avx512(const uint8_t* row, float* out, int n) noexcept {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        const __m512 dv = _mm512_set1_ps(h2f(u16(blk)));
        const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (blk + 2))));
        const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (blk + 18))));
        _mm512_storeu_ps(out + b * 32 + 0, _mm512_mul_ps(f0, dv));
        _mm512_storeu_ps(out + b * 32 + 16, _mm512_mul_ps(f1, dv));
    }
}

void dequant_row_iq4_nl_avx512(const uint8_t* row, float* out, int n) noexcept {
    const __m128i tbl = _mm_load_si128((const __m128i*) kIq4NlTable);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        const __m512 dv = _mm512_set1_ps(h2f(u16(blk)));
        const __m128i raw = _mm_loadu_si128((const __m128i*) (blk + 2));
        const __m128i q_lo = _mm_shuffle_epi8(tbl, _mm_and_si128(raw, m4));
        const __m128i q_hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
        _mm512_storeu_ps(out + b * 32 + 0, _mm512_mul_ps(dv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo))));
        _mm512_storeu_ps(out + b * 32 + 16, _mm512_mul_ps(dv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi))));
    }
}

void dequant_row_bf16_avx512(const uint8_t* row, float* out, int n) noexcept {
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m256i u = _mm256_loadu_si256((const __m256i*) (row + 2 * (size_t) j));
        _mm512_storeu_ps(out + j, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u), 16)));
    }
    for (; j < n; ++j) {
        const uint32_t w = (uint32_t) u16(row + 2 * (size_t) j) << 16;
        float f;
        std::memcpy(&f, &w, 4);
        out[j] = f;
    }
}

void dequant_row_q5_0_avx512(const uint8_t* row, float* out, int n) noexcept {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i mhi = _mm_set1_epi8((char) 0xf0);
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 22;
        const __m512 dv = _mm512_set1_ps(h2f(u16(blk)));
        const uint32_t h = u32(blk + 2);
        const __m128i raw = _mm_loadu_si128((const __m128i*) (blk + 6));
        const __m128i lo = _mm_and_si128(raw, m4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        const __m128i s_lo = _mm_mask_add_epi8(lo, (__mmask16) (~h & 0xffffu), lo, mhi);
        const __m128i s_hi = _mm_mask_add_epi8(hi, (__mmask16) (~(h >> 16) & 0xffffu), hi, mhi);
        _mm512_storeu_ps(out + b * 32 + 0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(s_lo)), dv));
        _mm512_storeu_ps(out + b * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(s_hi)), dv));
    }
}

void dequant_row_q5_1_avx512(const uint8_t* row, float* out, int n) noexcept {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i b5 = _mm_set1_epi8(0x10);
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 24;
        const __m512 dv = _mm512_set1_ps(h2f(u16(blk)));
        const __m512 mv = _mm512_set1_ps(h2f(u16(blk + 2)));
        const uint32_t h = u32(blk + 4);
        const __m128i raw = _mm_loadu_si128((const __m128i*) (blk + 8));
        const __m128i lo = _mm_and_si128(raw, m4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        const __m128i u_lo = _mm_mask_add_epi8(lo, (__mmask16) (h & 0xffffu), lo, b5);
        const __m128i u_hi = _mm_mask_add_epi8(hi, (__mmask16) (h >> 16), hi, b5);
        // Separate vmulps + vaddps (never FMA) to match scalar `(float) x * d + m` bit-for-bit.
        _mm512_storeu_ps(out + b * 32 + 0,
                         _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(u_lo)), dv), mv));
        _mm512_storeu_ps(out + b * 32 + 16,
                         _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(u_hi)), dv), mv));
    }
}

}  // namespace basalt::kernels::cpu
