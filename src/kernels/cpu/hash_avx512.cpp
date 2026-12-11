// src/kernels/cpu/hash_avx512.cpp - AVX-512VL + AVX-512DQ 4-lane 64-bit xxHash64 (`_mm256_mullo_epi64` +
// `_mm256_rol_epi64`), producing identical 64-bit digests to scalar conversation_store_hash for every length and seed.
#include "basalt/kernels/cpu/hash_avx512.hpp"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr uint64_t P1 = 11400714785074694791ull;
constexpr uint64_t P2 = 14029467366897019727ull;
constexpr uint64_t P3 = 1609587929392839161ull;
constexpr uint64_t P4 = 9650029242287828579ull;
constexpr uint64_t P5 = 2870177450012600261ull;

inline uint64_t rotl(uint64_t x, int r) noexcept { return (x << r) | (x >> (64 - r)); }
inline uint64_t round1(uint64_t acc, uint64_t in) noexcept { return rotl(acc + in * P2, 31) * P1; }
inline uint64_t merge(uint64_t acc, uint64_t v) noexcept { return (acc ^ round1(0, v)) * P1 + P4; }
inline uint64_t load64(const uint8_t* p) noexcept { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t load32(const uint8_t* p) noexcept { uint32_t v; std::memcpy(&v, p, 4); return v; }

}  // namespace

uint64_t xxh64_avx512(const void* data, size_t n, uint64_t seed) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h;
    if (n >= 32) {
        __m256i v = _mm256_setr_epi64x((long long) (seed + P1 + P2),
                                       (long long) (seed + P2),
                                       (long long) seed,
                                       (long long) (seed - P1));
        const __m256i vp1 = _mm256_set1_epi64x((long long) P1);
        const __m256i vp2 = _mm256_set1_epi64x((long long) P2);
        const uint8_t* const limit = end - 32;
        do {
            const __m256i in = _mm256_loadu_si256((const __m256i*) p);
            v = _mm256_add_epi64(v, _mm256_mullo_epi64(in, vp2));
            v = _mm256_mullo_epi64(_mm256_rol_epi64(v, 31), vp1);
            p += 32;
        } while (p <= limit);
        alignas(32) uint64_t lanes[4];
        _mm256_store_si256((__m256i*) lanes, v);
        const uint64_t a = lanes[0], b = lanes[1], c = lanes[2], d = lanes[3];
        h = rotl(a, 1) + rotl(b, 7) + rotl(c, 12) + rotl(d, 18);
        h = merge(h, a);
        h = merge(h, b);
        h = merge(h, c);
        h = merge(h, d);
    } else {
        h = seed + P5;
    }
    h += (uint64_t) n;
    for (; p + 8 <= end; p += 8) h = rotl(h ^ round1(0, load64(p)), 27) * P1 + P4;
    if (p + 4 <= end) {
        h = rotl(h ^ (uint64_t) load32(p) * P1, 23) * P2 + P3;
        p += 4;
    }
    for (; p < end; ++p) h = rotl(h ^ (uint64_t) *p * P5, 11) * P1;
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

}  // namespace basalt::kernels::cpu
