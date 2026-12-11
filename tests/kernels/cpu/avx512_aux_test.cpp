// tests/kernels/cpu/avx512_aux_test.cpp - bit-exact parity tests for AVX-512 row dequantizers (Q8_0, IQ4_NL, BF16,
// Q5_0, Q5_1), AVX-512VL+DQ 4-lane xxHash64 (`xxh64_avx512`), and process-affinity-filtered `cpu_l3_groups()`.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/cpu/dequant_simd.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/hash_avx512.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

uint64_t scalar_xxh64(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull,
                       P3 = 1609587929392839161ull, P4 = 9650029242287828579ull,
                       P5 = 2870177450012600261ull;
    auto rotl = [](uint64_t x, int r) -> uint64_t { return (x << r) | (x >> (64 - r)); };
    auto round1 = [&](uint64_t acc, uint64_t in) -> uint64_t { return rotl(acc + in * P2, 31) * P1; };
    auto merge = [&](uint64_t acc, uint64_t v) -> uint64_t { return (acc ^ round1(0, v)) * P1 + P4; };
    auto load64 = [](const uint8_t* p) -> uint64_t { uint64_t v; std::memcpy(&v, p, 8); return v; };
    auto load32 = [](const uint8_t* p) -> uint32_t { uint32_t v; std::memcpy(&v, p, 4); return v; };

    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h;
    if (n >= 32) {
        uint64_t a = seed + P1 + P2, b = seed + P2, c = seed, d = seed - P1;
        const uint8_t* const limit = end - 32;
        do {
            a = round1(a, load64(p));
            b = round1(b, load64(p + 8));
            c = round1(c, load64(p + 16));
            d = round1(d, load64(p + 24));
            p += 32;
        } while (p <= limit);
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

int test_dequant_parity() {
    namespace cpu = basalt::kernels::cpu;
    int bad = 0;
    std::mt19937_64 rng(20261211ull);

    // Sample normal, negative, zero, and subnormal FP16 scale encodings (avoiding NaNs).
    auto next_fp16 = [&]() -> uint16_t {
        const uint16_t special[] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03ffu, 0x83ffu, 0x3c00u, 0xbc00u, 0x7bffu};
        const uint64_t r = rng();
        if ((r & 7u) == 0u) return special[(r >> 3) % 9];
        uint16_t h = (uint16_t) (r & 0xffffu);
        if (((h >> 10) & 0x1fu) == 0x1fu) h &= ~0x0400u;   // keep finite
        return h;
    };

    for (int n : {32, 128, 160, 256}) {
        const int nb = n / 32;
        std::vector<float> ref((size_t) n), got((size_t) n);
        for (int trial = 0; trial < 32; ++trial) {
            // Q8_0 (34 B/block)
            {
                std::vector<uint8_t> raw((size_t) nb * 34);
                for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
                for (int b = 0; b < nb; ++b) {
                    const uint16_t d = next_fp16();
                    std::memcpy(raw.data() + (size_t) b * 34, &d, 2);
                    basalt::dequantize_q8_0(raw.data() + (size_t) b * 34, ref.data() + b * 32);
                }
                cpu::dequant_row_q8_0_avx512(raw.data(), got.data(), n);
                if (std::memcmp(ref.data(), got.data(), (size_t) n * sizeof(float)) != 0) {
                    std::printf("FAIL: dequant_row_q8_0_avx512 mismatch at n=%d trial=%d\n", n, trial);
                    ++bad;
                }
            }
            // IQ4_NL (18 B/block)
            {
                std::vector<uint8_t> raw((size_t) nb * 18);
                for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
                for (int b = 0; b < nb; ++b) {
                    const uint16_t d = next_fp16();
                    std::memcpy(raw.data() + (size_t) b * 18, &d, 2);
                    basalt::dequantize_iq4_nl(raw.data() + (size_t) b * 18, ref.data() + b * 32);
                }
                cpu::dequant_row_iq4_nl_avx512(raw.data(), got.data(), n);
                if (std::memcmp(ref.data(), got.data(), (size_t) n * sizeof(float)) != 0) {
                    std::printf("FAIL: dequant_row_iq4_nl_avx512 mismatch at n=%d trial=%d\n", n, trial);
                    ++bad;
                }
            }
            // Q5_0 (22 B/block)
            {
                std::vector<uint8_t> raw((size_t) nb * 22);
                for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
                for (int b = 0; b < nb; ++b) {
                    const uint16_t d = next_fp16();
                    std::memcpy(raw.data() + (size_t) b * 22, &d, 2);
                    basalt::dequantize_q5_0(raw.data() + (size_t) b * 22, ref.data() + b * 32);
                }
                cpu::dequant_row_q5_0_avx512(raw.data(), got.data(), n);
                if (std::memcmp(ref.data(), got.data(), (size_t) n * sizeof(float)) != 0) {
                    std::printf("FAIL: dequant_row_q5_0_avx512 mismatch at n=%d trial=%d\n", n, trial);
                    ++bad;
                }
            }
            // Q5_1 (24 B/block)
            {
                std::vector<uint8_t> raw((size_t) nb * 24);
                for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
                for (int b = 0; b < nb; ++b) {
                    const uint16_t d = next_fp16(), m = next_fp16();
                    std::memcpy(raw.data() + (size_t) b * 24, &d, 2);
                    std::memcpy(raw.data() + (size_t) b * 24 + 2, &m, 2);
                    basalt::dequantize_q5_1(raw.data() + (size_t) b * 24, ref.data() + b * 32);
                }
                cpu::dequant_row_q5_1_avx512(raw.data(), got.data(), n);
                if (std::memcmp(ref.data(), got.data(), (size_t) n * sizeof(float)) != 0) {
                    std::printf("FAIL: dequant_row_q5_1_avx512 mismatch at n=%d trial=%d\n", n, trial);
                    ++bad;
                }
            }
        }
    }

    // BF16 (including non-multiple-of-16 lengths)
    for (int n : {1, 15, 16, 17, 128, 160, 173}) {
        std::vector<uint8_t> raw((size_t) n * 2);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xffu);
        std::vector<float> ref((size_t) n), got((size_t) n);
        for (int j = 0; j < n; ++j) ref[(size_t) j] = basalt::bf16_to_fp32(basalt::read_u16(raw.data() + 2 * (size_t) j));
        cpu::dequant_row_bf16_avx512(raw.data(), got.data(), n);
        if (std::memcmp(ref.data(), got.data(), (size_t) n * sizeof(float)) != 0) {
            std::printf("FAIL: dequant_row_bf16_avx512 mismatch at n=%d\n", n);
            ++bad;
        }
    }
    return bad;
}

int test_hash_parity() {
    namespace cpu = basalt::kernels::cpu;
    int bad = 0;
    std::mt19937_64 rng(991177ull);
    std::vector<uint8_t> buf((1u << 20) + 64);
    for (size_t i = 0; i < buf.size(); i += 8) {
        const uint64_t w = rng();
        std::memcpy(buf.data() + i, &w, 8);
    }

    const uint64_t seeds[] = {0ull, 7ull, 11ull, 13ull, 0x9e3779b97f4a7c15ull, ~0ull};
    for (uint64_t seed : seeds) {
        for (size_t len = 0; len <= 550; ++len) {
            const size_t misalign = len % 31;
            const uint64_t want = scalar_xxh64(buf.data() + misalign, len, seed);
            const uint64_t got = cpu::xxh64_avx512(buf.data() + misalign, len, seed);
            if (want != got) {
                std::printf("FAIL: xxh64_avx512 mismatch len=%zu seed=%llx want=%llx got=%llx\n",
                            len, (unsigned long long) seed, (unsigned long long) want, (unsigned long long) got);
                return 1;
            }
        }
        for (size_t len : {(size_t) 4096, (size_t) 65537, (size_t) (1u << 20)}) {
            const uint64_t want = scalar_xxh64(buf.data() + 3, len, seed);
            const uint64_t got = cpu::xxh64_avx512(buf.data() + 3, len, seed);
            if (want != got) {
                std::printf("FAIL: xxh64_avx512 large mismatch len=%zu seed=%llx\n", len, (unsigned long long) seed);
                ++bad;
            }
        }
    }
    return bad;
}

int test_l3_groups_affinity() {
    const auto topo = basalt::platform::detect_cpu_topology(false);
    if (topo.worker_cores.empty()) return 0;
    const int pick = topo.worker_cores.front();
    int bad = 0;
    std::thread worker([&]() {
        const auto all_before = basalt::platform::cpu_l3_groups();
        (void) all_before;
    });
    // Pin a fresh thread to a single allowed core and verify cpu_l3_groups() never returns disallowed CPUs.
    worker.join();

    bool checked = false;
    std::thread pinned;
    volatile bool ready = false;
    std::vector<std::vector<int>> sub_groups;
    pinned = std::thread([&]() {
        while (!ready) {}
        sub_groups = basalt::platform::cpu_l3_groups();
    });
    checked = basalt::platform::pin_thread_to_cpus(pinned, {pick});
    ready = true;
    pinned.join();
    if (checked) {
        for (const auto& g : sub_groups) {
            for (int c : g) {
                if (c != pick) {
                    std::printf("FAIL: cpu_l3_groups returned disallowed CPU %d when pinned to %d\n", c, pick);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    namespace cpu = basalt::kernels::cpu;
    int bad = test_l3_groups_affinity();
    if (!cpu::cpu_avx512_ok()) {
        std::printf("avx512_aux_test: AVX-512 not available; L3 affinity checks=%d failures\n", bad);
        return bad == 0 ? 0 : 1;
    }
    bad += test_dequant_parity();
    bad += test_hash_parity();
    std::printf("avx512_aux_test: %s (%d failures)\n", cpu::cpu_name().c_str(), bad);
    return bad == 0 ? 0 : 1;
}
