// src/kernels/cpu/kq_avx512_bf16.cpp - AVX-512 BF16 (`vdpbf16ps`) multi-token router dot product.
// Compiled with -mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mfma; reached only when cpu_avx512_bf16_ok() is true.
//
// Input activations `x` are FP32 and router weights `w` are BF16.  Decomposing `x` once per call into two BF16 limbs
// `x_hi = bf16(x)` and `x_lo = bf16(x - fp32(x_hi))` retains 16+ mantissa bits (~5e-7 relative error vs FP64) while
// streaming 32 BF16 weights (64 B = one full cache line) per ZMM load without integer widen/shift instructions.
#include "basalt/kernels/cpu/kq_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {

void bf16_rows_dot_multi_avx512_bf16(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (rows <= 0 || nt <= 0 || cols <= 0) return;
    const int cols32 = (cols + 31) & ~31;
    thread_local std::vector<uint16_t> x_hi_buf, x_lo_buf;
    const size_t total = (size_t) nt * (size_t) cols32;
    if (x_hi_buf.size() < total) {
        x_hi_buf.resize(total);
        x_lo_buf.resize(total);
    }
    for (int t = 0; t < nt; ++t) {
        const float* xt = x + (size_t) t * (size_t) cols;
        uint16_t* hi = x_hi_buf.data() + (size_t) t * (size_t) cols32;
        uint16_t* lo = x_lo_buf.data() + (size_t) t * (size_t) cols32;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            const __m512 xv = _mm512_loadu_ps(xt + c);
            const __m256bh hb = _mm512_cvtneps_pbh(xv);
            const __m512 hf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i) hb), 16));
            const __m256bh lb = _mm512_cvtneps_pbh(_mm512_sub_ps(xv, hf));
            _mm256_storeu_si256((__m256i*) (hi + c), (__m256i) hb);
            _mm256_storeu_si256((__m256i*) (lo + c), (__m256i) lb);
        }
        if (c < cols) {
            const __mmask16 mk = (__mmask16) ((1u << (cols - c)) - 1u);
            const __m512 xv = _mm512_maskz_loadu_ps(mk, xt + c);
            const __m256bh hb = _mm512_cvtneps_pbh(xv);
            const __m512 hf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i) hb), 16));
            const __m256bh lb = _mm512_cvtneps_pbh(_mm512_sub_ps(xv, hf));
            _mm256_storeu_si256((__m256i*) (hi + c), (__m256i) hb);
            _mm256_storeu_si256((__m256i*) (lo + c), (__m256i) lb);
            c += 16;
        }
        for (; c < cols32; ++c) {
            hi[c] = 0;
            lo[c] = 0;
        }
    }

    constexpr int kChunkT = 4;
    for (int t0 = 0; t0 < nt; t0 += kChunkT) {
        const int m = std::min(kChunkT, nt - t0);
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            __m512 acc[4][kChunkT];
            for (int i = 0; i < 4; ++i)
                for (int t = 0; t < m; ++t) acc[i][t] = _mm512_setzero_ps();
            const uint16_t* wr[4] = {
                w + (size_t) (r + 0) * (size_t) cols,
                w + (size_t) (r + 1) * (size_t) cols,
                w + (size_t) (r + 2) * (size_t) cols,
                w + (size_t) (r + 3) * (size_t) cols,
            };
            int c = 0;
            for (; c + 32 <= cols; c += 32) {
                const __m512bh w0 = (__m512bh) _mm512_loadu_si512(wr[0] + c);
                const __m512bh w1 = (__m512bh) _mm512_loadu_si512(wr[1] + c);
                const __m512bh w2 = (__m512bh) _mm512_loadu_si512(wr[2] + c);
                const __m512bh w3 = (__m512bh) _mm512_loadu_si512(wr[3] + c);
                for (int t = 0; t < m; ++t) {
                    const size_t off = (size_t) (t0 + t) * (size_t) cols32 + c;
                    const __m512bh xh = (__m512bh) _mm512_loadu_si512(x_hi_buf.data() + off);
                    const __m512bh xl = (__m512bh) _mm512_loadu_si512(x_lo_buf.data() + off);
                    acc[0][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[0][t], xh, w0), xl, w0);
                    acc[1][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[1][t], xh, w1), xl, w1);
                    acc[2][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[2][t], xh, w2), xl, w2);
                    acc[3][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[3][t], xh, w3), xl, w3);
                }
            }
            if (c < cols) {
                const __mmask32 mk = (__mmask32) ((1ull << (cols - c)) - 1ull);
                const __m512bh w0 = (__m512bh) _mm512_maskz_loadu_epi16(mk, wr[0] + c);
                const __m512bh w1 = (__m512bh) _mm512_maskz_loadu_epi16(mk, wr[1] + c);
                const __m512bh w2 = (__m512bh) _mm512_maskz_loadu_epi16(mk, wr[2] + c);
                const __m512bh w3 = (__m512bh) _mm512_maskz_loadu_epi16(mk, wr[3] + c);
                for (int t = 0; t < m; ++t) {
                    const size_t off = (size_t) (t0 + t) * (size_t) cols32 + c;
                    const __m512bh xh = (__m512bh) _mm512_loadu_si512(x_hi_buf.data() + off);
                    const __m512bh xl = (__m512bh) _mm512_loadu_si512(x_lo_buf.data() + off);
                    acc[0][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[0][t], xh, w0), xl, w0);
                    acc[1][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[1][t], xh, w1), xl, w1);
                    acc[2][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[2][t], xh, w2), xl, w2);
                    acc[3][t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[3][t], xh, w3), xl, w3);
                }
            }
            for (int i = 0; i < 4; ++i)
                for (int t = 0; t < m; ++t)
                    out[(size_t) (t0 + t) * (size_t) rows + r + i] = _mm512_reduce_add_ps(acc[i][t]);
        }
        for (; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m512 acc[kChunkT];
            for (int t = 0; t < m; ++t) acc[t] = _mm512_setzero_ps();
            int c = 0;
            for (; c + 32 <= cols; c += 32) {
                const __m512bh wv = (__m512bh) _mm512_loadu_si512(wr + c);
                for (int t = 0; t < m; ++t) {
                    const size_t off = (size_t) (t0 + t) * (size_t) cols32 + c;
                    const __m512bh xh = (__m512bh) _mm512_loadu_si512(x_hi_buf.data() + off);
                    const __m512bh xl = (__m512bh) _mm512_loadu_si512(x_lo_buf.data() + off);
                    acc[t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[t], xh, wv), xl, wv);
                }
            }
            if (c < cols) {
                const __mmask32 mk = (__mmask32) ((1ull << (cols - c)) - 1ull);
                const __m512bh wv = (__m512bh) _mm512_maskz_loadu_epi16(mk, wr + c);
                for (int t = 0; t < m; ++t) {
                    const size_t off = (size_t) (t0 + t) * (size_t) cols32 + c;
                    const __m512bh xh = (__m512bh) _mm512_loadu_si512(x_hi_buf.data() + off);
                    const __m512bh xl = (__m512bh) _mm512_loadu_si512(x_lo_buf.data() + off);
                    acc[t] = _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc[t], xh, wv), xl, wv);
                }
            }
            for (int t = 0; t < m; ++t)
                out[(size_t) (t0 + t) * (size_t) rows + r] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

}  // namespace basalt::kernels::cpu
