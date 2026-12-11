// include/basalt/kernels/cpu/hash_avx512.hpp - AVX-512VL + AVX-512DQ 4-lane 64-bit xxHash64 (`vpmullq` + `vprolq`),
// bit-for-bit identical to scalar conversation_store_hash for all byte lengths and seeds.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

uint64_t xxh64_avx512(const void* data, size_t n, uint64_t seed) noexcept;

}  // namespace basalt::kernels::cpu
