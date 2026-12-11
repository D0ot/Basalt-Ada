// include/basalt/kernels/cpu/dequant_simd.hpp - AVX-512 + F16C row dequantizers for GGUF row tables (Q8_0, IQ4_NL,
// BF16, Q5_0, Q5_1), bit-exact against basalt::dequantize_* scalar references.
#pragma once

#include <cstdint>

namespace basalt::kernels::cpu {

/// Dequantize `n` elements (a multiple of 32 for block formats) into `out`, bit-for-bit equal to scalar dequantizers.
void dequant_row_q8_0_avx512(const uint8_t* row, float* out, int n) noexcept;
void dequant_row_iq4_nl_avx512(const uint8_t* row, float* out, int n) noexcept;
void dequant_row_bf16_avx512(const uint8_t* row, float* out, int n) noexcept;
void dequant_row_q5_0_avx512(const uint8_t* row, float* out, int n) noexcept;
void dequant_row_q5_1_avx512(const uint8_t* row, float* out, int n) noexcept;

}  // namespace basalt::kernels::cpu
