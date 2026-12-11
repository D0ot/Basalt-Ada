// src/kernels/cpu/kq_avx512.cpp - 512-bit AVX-512 VNNI multi-token dot products for K-quant (Q2_K..Q6_K), Q5_0, Q5_1,
// Q8_0, and BF16 router rows.  Every quantized format decodes 64 weights per ZMM step once for all tokens in the
// verify group and folds integer accumulators to ggml-cpu's 8-lane order so every token matches ggml's vec_dot bit-for-bit.
#include "basalt/kernels/cpu/kq_avx512.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr int MAXT = 8;

inline uint32_t u32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline __m512i pack256(const __m256i lo, const __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline __m256i fold512_epi32(const __m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
}

// Unpack two 16-byte nibble arrays (32 values each, split-half layout) into 64 bytes [b0: 0..31 | b1: 0..31].
inline __m512i unpack_nibbles_2x32(const uint8_t* qs0, const uint8_t* qs1) {
    const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) qs0)),
                                                _mm_loadu_si128((const __m128i*) qs1), 1);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i lo = _mm256_and_si256(raw, m4);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
    const __m512i lh = pack256(lo, hi);
    return _mm512_shuffle_i64x2(lh, lh, _MM_SHUFFLE(3, 1, 2, 0));
}

inline __m256i unpack_nibbles_32(const uint8_t* qs) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) qs);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    return _mm256_and_si256(_mm256_set1_epi8(0x0f), bytes);
}

alignas(32) constexpr uint8_t k_shuffle_k4[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_k4 + i); }

alignas(32) constexpr uint8_t k_shuffle_q3k[128] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_q3k(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_q3k + i); }

alignas(16) constexpr uint8_t k_shuffle_q6k[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15};
inline __m128i get_scale_shuffle_q6k(int i) { return _mm_load_si128((const __m128i*) k_shuffle_q6k + i); }

// ---- Q2_K x Q8_K (64 values per 512-bit VNNI step)
template<int NT, int K0>
inline void q2k_pair(const __m256i q2bits, const __m256i scales_j, const __m512i m3, const void* const* act, int i,
                     int q8_off, __m512i* sumi) {
    const __m512i q2_raw = pack256(K0 == 0 ? q2bits : _mm256_srli_epi16(q2bits, 2 * K0),
                                   _mm256_srli_epi16(q2bits, 2 * (K0 + 1)));
    const __m512i q2 = _mm512_and_si512(q2_raw, m3);
    const __m512i sc = pack256(_mm256_shuffle_epi8(scales_j, get_scale_shuffle_q3k(K0)),
                               _mm256_shuffle_epi8(scales_j, get_scale_shuffle_q3k(K0 + 1)));
    for (int t = 0; t < NT; ++t) {
        const __m512i q8 = _mm512_loadu_si512((const void*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q2, q8), sc);
    }
}

template<int NT>
void q2k_dot(const block_q2_K* x, int nb, const void* const* act, float* res) {
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* dm_ptr = (const uint8_t*) &x[i] + sizeof(block_q2_K) - 4;
        const float xd = half_at(dm_ptr, 0), xdmin = half_at(dm_ptr, 1);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mins8);
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y->bsums));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[t]);
            sumi[t] = _mm512_setzero_si512();
        }
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i sc0 = _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1);
        const __m256i sc1 = _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1);

        const __m256i q2_0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        q2k_pair<NT, 0>(q2_0, sc0, m3, act, i, 0, sumi);
        q2k_pair<NT, 2>(q2_0, sc0, m3, act, i, 64, sumi);

        const __m256i q2_1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        q2k_pair<NT, 0>(q2_1, sc1, m3, act, i, 128, sumi);
        q2k_pair<NT, 2>(q2_1, sc1, m3, act, i, 192, sumi);

        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold512_epi32(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q3_K x Q8_K (64 values per 512-bit VNNI step)
template<int NT, int B0>
inline void q3k_pair(const __m256i q3bits, const __m256i hbits, const __m256i scales_j, const __m512i m3,
                     const void* const* act, int i, __m512i* sumi) {
    constexpr int k0 = B0 & 3;
    constexpr int k1 = (B0 + 1) & 3;
    const __m512i q3l = _mm512_and_si512(
        pack256(k0 == 0 ? q3bits : _mm256_srli_epi16(q3bits, 2 * k0), _mm256_srli_epi16(q3bits, 2 * k1)), m3);
    const __m256i h0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_set1_epi8((char) (1u << B0))), B0), 2);
    const __m256i h1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_set1_epi8((char) (1u << (B0 + 1)))), B0 + 1), 2);
    const __m512i q3h = pack256(h0, h1);
    const __m512i sc = pack256(_mm256_shuffle_epi8(scales_j, get_scale_shuffle_q3k(k0)),
                               _mm256_shuffle_epi8(scales_j, get_scale_shuffle_q3k(k1)));
    constexpr int q8_off = B0 * 32;
    for (int t = 0; t < NT; ++t) {
        const __m512i q8 = _mm512_loadu_si512((const void*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        const __m512i p16 = _mm512_sub_epi16(_mm512_maddubs_epi16(q3l, q8), _mm512_maddubs_epi16(q3h, q8));
        sumi[t] = _mm512_dpwssd_epi32(sumi[t], p16, sc);
    }
}

template<int NT>
void q3k_dot(const block_q3_K* x, int nb, const void* const* act, float* res) {
    constexpr uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i sc0 = _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1);
        const __m256i sc1 = _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1);
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm512_setzero_si512();

        const __m256i q3b0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        q3k_pair<NT, 0>(q3b0, hbits, sc0, m3, act, i, sumi);
        q3k_pair<NT, 2>(q3b0, hbits, sc0, m3, act, i, sumi);

        const __m256i q3b1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        q3k_pair<NT, 4>(q3b1, hbits, sc1, m3, act, i, sumi);
        q3k_pair<NT, 6>(q3b1, hbits, sc1, m3, act, i, sumi);

        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold512_epi32(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q4_K x Q8_K (64 values per 512-bit VNNI step)
template<int NT>
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu, kmask2 = 0x0f0f0f0fu, kmask3 = 0x03030303u;
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            sumi[t] = _mm512_setzero_si512();
        }
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i raw = _mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32));
            const __m512i q4 = pack256(_mm256_and_si256(raw, m4),
                                       _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4));
            const __m512i sc = pack256(_mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0)),
                                       _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1)));
            const int q8_off = j * 64;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8 = _mm512_loadu_si512((const void*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
                sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q4, q8), sc);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold512_epi32(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K x Q8_K (64 values per 512-bit VNNI step)
template<int NT, int B0>
inline void q5k_pair(const __m256i q5bits, const __m256i hbits, const __m256i scales, const __m256i m4,
                     const void* const* act, int i, __m512i* sumi) {
    const __m256i q5l0 = _mm256_and_si256(q5bits, m4);
    const __m256i q5l1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
    const __m256i q5h0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1u << B0))), B0), 4);
    const __m256i q5h1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1u << (B0 + 1)))), B0 + 1), 4);
    const __m512i q5 = _mm512_add_epi8(pack256(q5l0, q5l1), pack256(q5h0, q5h1));
    const __m512i sc = pack256(_mm256_shuffle_epi8(scales, get_scale_shuffle_k4(B0)),
                               _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(B0 + 1)));
    constexpr int q8_off = B0 * 32;
    for (int t = 0; t < NT; ++t) {
        const __m512i q8 = _mm512_loadu_si512((const void*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q5, q8), sc);
    }
}

template<int NT>
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu, kmask2 = 0x0f0f0f0fu, kmask3 = 0x03030303u;
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m128i mzero = _mm_setzero_si128();
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
            sumi[t] = _mm512_setzero_si512();
        }
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        q5k_pair<NT, 0>(_mm256_loadu_si256((const __m256i*) (x[i].qs + 0)), hbits, scales, m4, act, i, sumi);
        q5k_pair<NT, 2>(_mm256_loadu_si256((const __m256i*) (x[i].qs + 32)), hbits, scales, m4, act, i, sumi);
        q5k_pair<NT, 4>(_mm256_loadu_si256((const __m256i*) (x[i].qs + 64)), hbits, scales, m4, act, i, sumi);
        q5k_pair<NT, 6>(_mm256_loadu_si256((const __m256i*) (x[i].qs + 96)), hbits, scales, m4, act, i, sumi);
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold512_epi32(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K x Q8_K (64 values per 512-bit VNNI step)
template<int NT, int K0>
inline void q6k_pair(const __m512i ql64, const __m256i qh, const __m128i scales, int is_base, int q8_off,
                     const __m512i m4, const __m512i m2, const __m512i m32s, const void* const* act, int i,
                     __m512i* sumi) {
    const __m512i q4l = (K0 == 0) ? _mm512_and_si512(ql64, m4) : _mm512_and_si512(_mm512_srli_epi16(ql64, 4), m4);
    const __m512i q4h = _mm512_slli_epi16(
        _mm512_and_si512(pack256(K0 == 0 ? qh : _mm256_srli_epi16(qh, 2 * K0), _mm256_srli_epi16(qh, 2 * (K0 + 1))), m2), 4);
    const __m512i q6 = _mm512_or_si512(q4l, q4h);
    const __m512i sc = pack256(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is_base + K0))),
                               _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is_base + K0 + 1))));
    for (int t = 0; t < NT; ++t) {
        const __m512i q8 = _mm512_loadu_si512((const void*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        const __m512i p16 = _mm512_sub_epi16(_mm512_maddubs_epi16(q6, q8), _mm512_maddubs_epi16(m32s, q8));
        sumi[t] = _mm512_dpwssd_epi32(sumi[t], p16, sc);
    }
}

template<int NT>
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i m2 = _mm512_set1_epi8(3);
    const __m512i m32s = _mm512_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm512_setzero_si512();
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m512i ql64 = _mm512_loadu_si512((const void*) (x[i].ql + j * 64));
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (x[i].qh + j * 32));
            q6k_pair<NT, 0>(ql64, qh, scales, j * 4, j * 128, m4, m2, m32s, act, i, sumi);
            q6k_pair<NT, 2>(ql64, qh, scales, j * 4, j * 128 + 64, m4, m2, m32s, act, i, sumi);
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold512_epi32(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q5_0 x Q8_0 (2 blocks = 64 values per 512-bit VNNI step, kmovq high-bit mask)
template<int NT>
void q5_0_dot(const block_q5_0* x, int nb, const void* const* act, float* res) {
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i mhi512 = _mm512_set1_epi8((char) 0xf0);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const float xd0 = h2f(x[ib].d), xd1 = h2f(x[ib + 1].d);
        const __m512i nibs = unpack_nibbles_2x32(x[ib].qs, x[ib + 1].qs);
        const uint64_t h64 = (uint64_t) u32(x[ib].qh) | ((uint64_t) u32(x[ib + 1].qh) << 32);
        const __m512i qx = _mm512_mask_add_epi8(nibs, _cvtu64_mask64(~h64), nibs, mhi512);
        const __m512i ax = _mm512_abs_epi8(qx);
        const __mmask64 mx = _mm512_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m512i qy = pack256(_mm256_loadu_si256((const __m256i*) y[0].qs),
                                       _mm256_loadu_si256((const __m256i*) y[1].qs));
            const __m512i sy = _mm512_mask_sub_epi8(qy, mx, zero512, qy);
            const __m512i p = _mm512_dpbusd_epi32(zero512, ax, sy);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd0 * h2f(y[0].d)),
                                     _mm256_cvtepi32_ps(_mm512_castsi512_si256(p)), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd1 * h2f(y[1].d)),
                                     _mm256_cvtepi32_ps(_mm512_extracti32x8_epi32(p, 1)), acc[t]);
        }
    }
    if (ib < nb) {
        const __m256i zero256 = _mm256_setzero_si256();
        const float xd = h2f(x[ib].d);
        const __m256i nibs = unpack_nibbles_32(x[ib].qs);
        const __m256i qx = _mm256_mask_add_epi8(nibs, (__mmask32) ~u32(x[ib].qh), nibs, _mm256_set1_epi8((char) 0xf0));
        const __m256i ax = _mm256_abs_epi8(qx);
        const __mmask32 mx = _mm256_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_mask_sub_epi8(qy, mx, zero256, qy);
            const __m256i p = _mm256_dpbusd_epi32(zero256, ax, sy);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(y->d)), _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q5_1 x Q8_1 (2 blocks = 64 values per 512-bit VNNI step; unsigned qx in 0..31 needs no sign step)
template<int NT>
void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, float* res) {
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i b5_512 = _mm512_set1_epi8(0x10);
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const float dx0 = half_at(&x[ib], 0), xm0 = half_at(&x[ib], 1);
        const float dx1 = half_at(&x[ib + 1], 0), xm1 = half_at(&x[ib + 1], 1);
        const __m512i nibs = unpack_nibbles_2x32(x[ib].qs, x[ib + 1].qs);
        const uint64_t h64 = (uint64_t) u32(x[ib].qh) | ((uint64_t) u32(x[ib + 1].qh) << 32);
        const __m512i qx = _mm512_mask_add_epi8(nibs, _cvtu64_mask64(h64), nibs, b5_512);
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm0 * half_at(&y[0], 1);
            summs[t] += xm1 * half_at(&y[1], 1);
            const __m512i qy = pack256(_mm256_loadu_si256((const __m256i*) y[0].qs),
                                       _mm256_loadu_si256((const __m256i*) y[1].qs));
            const __m512i p = _mm512_dpbusd_epi32(zero512, qx, qy);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(p)),
                                     _mm256_mul_ps(_mm256_set1_ps(dx0), _mm256_set1_ps(half_at(&y[0], 0))), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti32x8_epi32(p, 1)),
                                     _mm256_mul_ps(_mm256_set1_ps(dx1), _mm256_set1_ps(half_at(&y[1], 0))), acc[t]);
        }
    }
    if (ib < nb) {
        const __m256i zero256 = _mm256_setzero_si256();
        const float dx = half_at(&x[ib], 0), xm = half_at(&x[ib], 1);
        const __m256i nibs = unpack_nibbles_32(x[ib].qs);
        const __m256i qx = _mm256_mask_add_epi8(nibs, (__mmask32) u32(x[ib].qh), nibs, _mm256_set1_epi8(0x10));
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256i p = _mm256_dpbusd_epi32(zero256, qx, _mm256_loadu_si256((const __m256i*) y->qs));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p),
                                     _mm256_mul_ps(_mm256_set1_ps(dx), _mm256_set1_ps(half_at(y, 0))), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q8_0 x Q8_0 (2 blocks = 64 values per 512-bit VNNI step)
template<int NT>
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, float* res) {
    const __m512i zero512 = _mm512_setzero_si512();
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const float xd0 = h2f(x[ib].d), xd1 = h2f(x[ib + 1].d);
        const __m512i qx = pack256(_mm256_loadu_si256((const __m256i*) x[ib].qs),
                                   _mm256_loadu_si256((const __m256i*) x[ib + 1].qs));
        const __m512i ax = _mm512_abs_epi8(qx);
        const __mmask64 mx = _mm512_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m512i qy = pack256(_mm256_loadu_si256((const __m256i*) y[0].qs),
                                       _mm256_loadu_si256((const __m256i*) y[1].qs));
            const __m512i sy = _mm512_mask_sub_epi8(qy, mx, zero512, qy);
            const __m512i p = _mm512_dpbusd_epi32(zero512, ax, sy);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd0 * h2f(y[0].d)),
                                     _mm256_cvtepi32_ps(_mm512_castsi512_si256(p)), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd1 * h2f(y[1].d)),
                                     _mm256_cvtepi32_ps(_mm512_extracti32x8_epi32(p, 1)), acc[t]);
        }
    }
    if (ib < nb) {
        const __m256i zero256 = _mm256_setzero_si256();
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_abs_epi8(qx);
        const __mmask32 mx = _mm256_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_mask_sub_epi8(qy, mx, zero256, qy);
            const __m256i p = _mm256_dpbusd_epi32(zero256, ax, sy);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(y->d)), _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template<int NT, typename DotFn>
void rows_loop(DotFn dot, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0,
               int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        dot(w + (size_t) r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT>
void rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
             int r1) {
    switch (type) {
        case GGML_TYPE_Q2_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q2k_dot<NT>((const block_q2_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q3_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q3k_dot<NT>((const block_q3_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q4_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q4k_dot<NT>((const block_q4_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q5_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5k_dot<NT>((const block_q5_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q6_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q6k_dot<NT>((const block_q6_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q5_0: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5_0_dot<NT>((const block_q5_0*) p, nb, a, s); }, w, row_bytes, n / QK5_0, act, out, r0, r1); break;
        case GGML_TYPE_Q5_1: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5_1_dot<NT>((const block_q5_1*) p, nb, a, s); }, w, row_bytes, n / QK5_1, act, out, r0, r1); break;
        case GGML_TYPE_Q8_0: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q8_0_dot<NT>((const block_q8_0*) p, nb, a, s); }, w, row_bytes, n / QK8_0, act, out, r0, r1); break;
        default: break;
    }
}

}  // namespace

bool kq512_supported(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0;
}

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kTile = 64;
    float ub[MAXT][kTile];
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[MAXT];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            kq512_rows(type, blob, gu_row, n, act + t0, m, ff + t0, a, b);
            kq512_rows(type, blob + up_off + (size_t) a * gu_row, gu_row, n, act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        }
    }
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        switch (m) {
            case 1: rows_nt<1>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: rows_nt<2>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: rows_nt<3>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: rows_nt<4>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 5: rows_nt<5>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 6: rows_nt<6>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 7: rows_nt<7>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 8: rows_nt<8>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

void bf16_rows_dot_multi_avx512(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (rows <= 0 || nt <= 0) return;
    constexpr int kChunkT = 4;   // 4 rows x 4 tokens = 16 ZMM accumulators, zero spills
    for (int t0 = 0; t0 < nt; t0 += kChunkT) {
        const int m = std::min(kChunkT, nt - t0);
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            __m512 acc[4][kChunkT];
            for (int i = 0; i < 4; ++i)
                for (int t = 0; t < m; ++t) acc[i][t] = _mm512_setzero_ps();
            const uint16_t* wr0 = w + (size_t) (r + 0) * (size_t) cols;
            const uint16_t* wr1 = w + (size_t) (r + 1) * (size_t) cols;
            const uint16_t* wr2 = w + (size_t) (r + 2) * (size_t) cols;
            const uint16_t* wr3 = w + (size_t) (r + 3) * (size_t) cols;
            int c = 0;
            for (; c + 16 <= cols; c += 16) {
                const __m512 wf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (wr0 + c))), 16));
                const __m512 wf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (wr1 + c))), 16));
                const __m512 wf2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (wr2 + c))), 16));
                const __m512 wf3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (wr3 + c))), 16));
                for (int t = 0; t < m; ++t) {
                    const __m512 xv = _mm512_loadu_ps(x + (size_t) (t0 + t) * (size_t) cols + c);
                    acc[0][t] = _mm512_fmadd_ps(wf0, xv, acc[0][t]);
                    acc[1][t] = _mm512_fmadd_ps(wf1, xv, acc[1][t]);
                    acc[2][t] = _mm512_fmadd_ps(wf2, xv, acc[2][t]);
                    acc[3][t] = _mm512_fmadd_ps(wf3, xv, acc[3][t]);
                }
            }
            for (int i = 0; i < 4; ++i) {
                const uint16_t* wri = w + (size_t) (r + i) * (size_t) cols;
                for (int t = 0; t < m; ++t) {
                    float s = _mm512_reduce_add_ps(acc[i][t]);
                    for (int cc = c; cc < cols; ++cc) {
                        const uint32_t bits = (uint32_t) wri[cc] << 16;
                        float wf;
                        std::memcpy(&wf, &bits, sizeof wf);
                        s = std::fma(wf, x[(size_t) (t0 + t) * (size_t) cols + cc], s);
                    }
                    out[(size_t) (t0 + t) * (size_t) rows + r + i] = s;
                }
            }
        }
        for (; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m512 acc[kChunkT];
            for (int t = 0; t < m; ++t) acc[t] = _mm512_setzero_ps();
            int c = 0;
            for (; c + 16 <= cols; c += 16) {
                const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (wr + c))), 16));
                for (int t = 0; t < m; ++t)
                    acc[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + (size_t) (t0 + t) * (size_t) cols + c), acc[t]);
            }
            for (int t = 0; t < m; ++t) {
                float s = _mm512_reduce_add_ps(acc[t]);
                for (int cc = c; cc < cols; ++cc) {
                    const uint32_t bits = (uint32_t) wr[cc] << 16;
                    float wf;
                    std::memcpy(&wf, &bits, sizeof wf);
                    s = std::fma(wf, x[(size_t) (t0 + t) * (size_t) cols + cc], s);
                }
                out[(size_t) (t0 + t) * (size_t) rows + r] = s;
            }
        }
    }
}

}  // namespace basalt::kernels::cpu
