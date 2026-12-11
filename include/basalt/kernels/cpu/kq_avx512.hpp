// include/basalt/kernels/cpu/kq_avx512.hpp - AVX-512 VNNI / BF16 multi-token dot products for K-quant, Q5_0, Q5_1,
// Q8_0, and BF16 router rows.  Every K-quant / Q5 / Q8 row kernel is bit-exact against ggml-cpu's single-token vec_dot.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), Q5_0 (6), Q5_1 (7), Q8_0 (8).
bool kq512_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void kq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// 512-bit ZMM FP32 FMA BF16 router dot product for `nt` tokens, out[t * rows + r].
void bf16_rows_dot_multi_avx512(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

/// AVX-512 BF16 (`vdpbf16ps`) two-limb FP32 x BF16 router dot product (rel < 1e-6 vs FP64), out[t * rows + r].
void bf16_rows_dot_multi_avx512_bf16(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}  // namespace basalt::kernels::cpu
