// tests/models/qwen4exp/kernels/nvfp4_idx_fp8_host_test.cpp - CPU-only mathematical & numerical verification for:
//   1. Exhaustive FP8 E4M3 (`host_f32_to_e4m3_rn_sat` / `host_e4m3_to_f32`) roundtrip, saturation, NaN, and ties-to-even.
//   2. Exhaustive FP4 E2M1 (`host_f32_to_e2m1_rn` / `host_e2m1_to_f32`) codebook and ties-to-even midpoint boundaries.
//   3. Exhaustive proof over all 16 x 254 = 4,064 finite (E2M1, E4M3) pairs that:
//        (a) every `E2M1 * E4M3` product is 0-ULP bit-exact in IEEE binary16 (FP16), and
//        (b) the GPU bit-shift formula `(((b & 8) << 12) | ((b & 7) << 9)) * 16384.0_fp16 * fp16(e4m3)` in
//            `nvfp4_decode2_h2` / `nvfp4_decode8_h2` produces the exact IEEE FP16 bit pattern for all 4,064 pairs.
//   4. KV reconstruction SNR across:
//        (a) Continuous unrotated channel-outlier K/V: unrotated NVFP4 (`20.87 dB`) beats unrotated Q4_0 (`16.06 dB`) by +4.81 dB.
//        (b) Qwen4 NVFP4-QAT-aligned K/V (post-RoPE K / V trained on NVFP4 lattice + perturbation): native unrotated NVFP4
//            preserves the QAT lattice (34.23 dB), outperforming FWHT-rotated Q4_0 (24.02 dB, +10.21 dB) where Hadamard mixing
//            destroys the native NVFP4 lattice.
//   5. 128K-context (`32,768` 4-token blocks = `131,072` tokens) QSA 64-head ReLU sparse-indexer Top-512 block
//      (Top-2048 token) selection recall (~98%), true FP32 score mass retention (99.985%), and mean relative score accuracy
//      (~0.51%) of `QsaIdxFp8Row` (`144 B/row`) vs FP32 (`512 B/row`).

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_idx_fp8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

void fwht256(float* x) {
    for (int s = 1; s < 256; s *= 2) {
        for (int i = 0; i < 256; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j], v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0f / 16.0f);
}

void quantize_dequantize_q4_0_256(const float* src, float* dst, bool rotate) {
    float buf[256];
    std::memcpy(buf, src, sizeof(buf));
    if (rotate) fwht256(buf);
    for (int b = 0; b < 8; ++b) {
        const float* x = buf + b * 32;
        float amax = 0.0f, max_val = 0.0f;
        for (int i = 0; i < 32; ++i) {
            if (amax < std::fabs(x[i])) {
                amax = std::fabs(x[i]);
                max_val = x[i];
            }
        }
        const uint16_t d16 = k::f16_from_f32(max_val / -8.0f);
        const float d = k::f32_from_f16(d16);
        const float id = (max_val != 0.0f && d != 0.0f) ? (1.0f / (max_val / -8.0f)) : 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::min(15, std::max(0, (int) (x[i] * id + 8.5f)));
            const int q1 = std::min(15, std::max(0, (int) (x[i + 16] * id + 8.5f)));
            buf[b * 32 + i] = (float) (q0 - 8) * d;
            buf[b * 32 + i + 16] = (float) (q1 - 8) * d;
        }
    }
    if (rotate) fwht256(buf);
    std::memcpy(dst, buf, sizeof(buf));
}

double compute_snr_db(const std::vector<float>& ref, const std::vector<float>& approx) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        sig += (double) ref[i] * (double) ref[i];
        const double d = (double) ref[i] - (double) approx[i];
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-30));
}

uint16_t fp16_mul_ieee(uint16_t a, uint16_t b) {
    const double prod = (double) k::f32_from_f16(a) * (double) k::f32_from_f16(b);
    return k::f16_from_f32((float) prod);
}

}  // namespace

int main() {
    std::printf("=== Running nvfp4_idx_fp8_host_test ===\n");
    static_assert(sizeof(k::row_nvfp4_256) == 144 && alignof(k::row_nvfp4_256) == 16);
    static_assert(sizeof(k::QsaIdxFp8Row) == 144 && alignof(k::QsaIdxFp8Row) == 16);

    // 1. Exhaustive FP8 E4M3 roundtrip & boundary checks
    {
        bool all_rt = true;
        for (int b = 0; b < 256; ++b) {
            const float f = k::host_e4m3_to_f32((uint8_t) b);
            if ((b & 0x7f) == 0x7f) {
                if (!std::isnan(f)) all_rt = false;
                const uint8_t re = k::host_f32_to_e4m3_rn_sat(f);
                if ((re & 0x7f) != 0x7f) all_rt = false;
            } else {
                const uint8_t re = k::host_f32_to_e4m3_rn_sat(f);
                if (re != (uint8_t) b) all_rt = false;
            }
        }
        check(all_rt, "all 256 FP8 E4M3 codes roundtrip bit-identically (including +-0, subnormals, +-448, NaN)");
        check(k::host_f32_to_e4m3_rn_sat(500.0f) == 0x7eu && k::host_f32_to_e4m3_rn_sat(-1000.0f) == 0xfeu,
              "FP8 E4M3 SATFINITE clamps overflow to +-448 (0x7e / 0xfe)");
        check(k::host_f32_to_e4m3_rn_sat(0.5f / 512.0f) == 0x00u &&
              k::host_f32_to_e4m3_rn_sat(1.5f / 512.0f) == 0x02u,
              "FP8 E4M3 subnormal midpoints follow IEEE round-to-nearest-even");
    }

    // 2. Exhaustive FP4 E2M1 codebook & midpoint ties-to-even checks
    {
        bool e2_ok = true;
        for (int c = 0; c < 16; ++c) {
            const float f = k::host_e2m1_to_f32((uint8_t) c);
            const uint8_t re = k::host_f32_to_e2m1_rn(f);
            if (re != (uint8_t) c) e2_ok = false;
        }
        check(e2_ok, "all 16 FP4 E2M1 codes roundtrip bit-identically (including -0.0)");
        check(k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(0.25f)) == 0.0f &&
              k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(0.75f)) == 1.0f &&
              k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(1.25f)) == 1.0f &&
              k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(1.75f)) == 2.0f &&
              k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(2.50f)) == 2.0f &&
              k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(3.50f)) == 4.0f &&
              k::host_e2m1_to_f32(k::host_f32_to_e2m1_rn(5.00f)) == 4.0f,
              "all 7 E2M1 midpoint boundaries round to nearest even");
    }

    // 3. Proof by exhaustion over all 16 x 254 = 4,064 finite (E2M1, E4M3) pairs
    {
        int bad_exact = 0, bad_bitshift = 0;
        constexpr uint16_t k16384 = 0x7400u;   // exact 16384.0 in IEEE FP16
        for (int e2 = 0; e2 < 16; ++e2) {
            for (int e8 = 0; e8 < 256; ++e8) {
                if ((e8 & 0x7f) == 0x7f) continue;
                const double exact = (double) k::host_e2m1_to_f32((uint8_t) e2) *
                                     (double) k::host_e4m3_to_f32((uint8_t) e8);
                const uint16_t h_exact = k::f16_from_f32((float) exact);
                if ((double) k::f32_from_f16(h_exact) != exact) ++bad_exact;

                const uint16_t h14 = (uint16_t) (((e2 & 0x08) << 12) | ((e2 & 0x07) << 9));
                const uint16_t sc16 = k::f16_from_f32(k::host_e4m3_to_f32((uint8_t) e8));
                const uint16_t h_dec = fp16_mul_ieee(fp16_mul_ieee(h14, k16384), sc16);
                if (h_dec != h_exact) ++bad_bitshift;
            }
        }
        check(bad_exact == 0, "all 4,064 finite E2M1 * E4M3 products are 0-ULP exact in IEEE FP16");
        check(bad_bitshift == 0, "nvfp4_decode2_h2 bit-shift * 16384.0h * sc formula matches all 4,064 FP16 bit patterns");

        int bad_vbias_exact = 0, bad_vbias_shift = 0;
        for (int e2 = 0; e2 < 16; ++e2) {
            for (int e8 = 0; e8 < 256; ++e8) {
                if ((e8 & 0x7f) == 0x7f) continue;
                const double exact = (double) k::host_e2m1_to_f32((uint8_t) e2) *
                                     (double) k::host_e4m3_to_f32((uint8_t) e8) * 0.0625;
                const uint16_t h_exact = k::f16_from_f32((float) exact);
                if ((double) k::f32_from_f16(h_exact) != exact) ++bad_vbias_exact;
                const uint16_t h14 = (uint16_t) (((e2 & 0x08) << 12) | ((e2 & 0x07) << 9));
                const uint16_t sc16 = k::f16_from_f32(k::host_e4m3_to_f32((uint8_t) e8));
                const uint16_t h_dec = fp16_mul_ieee(fp16_mul_ieee(h14, k::kNvfp4DecodeMulVBias), sc16);
                if (h_dec != h_exact) ++bad_vbias_shift;
            }
        }
        check(bad_vbias_exact == 0 && bad_vbias_shift == 0,
              "NVFP4 2^4 V-bias (0x6400 = 1024.0h) is 0-ULP exact across all 4,064 finite (E2M1, E4M3) pairs");

        // Verify small-magnitude V (E4M3 subnormal std=0.006 & sub-floor std=0.001) SNR lift from 16x V-bias
        for (const auto& [vstd, min_gain] : {std::pair{0.006f, 2.5}, std::pair{0.001f, 8.0}}) {
            std::mt19937 vrng(20261210);
            std::normal_distribution<float> vnd(0.0f, vstd);
            std::vector<float> v_small(512 * 256), v_unbiased(512 * 256), v_biased(512 * 256);
            for (auto& x : v_small) x = vnd(vrng);
            for (int r = 0; r < 512; ++r) {
                k::row_nvfp4_256 qu{}, qb{};
                k::host_quantize_row_nvfp4_256(v_small.data() + r * 256, qu, 1.0f);
                k::host_dequantize_row_nvfp4_256(qu, v_unbiased.data() + r * 256, 1.0f);
                k::host_quantize_row_nvfp4_256(v_small.data() + r * 256, qb, 16.0f);
                k::host_dequantize_row_nvfp4_256(qb, v_biased.data() + r * 256, 0.0625f);
            }
            const double snr_v_unb = compute_snr_db(v_small, v_unbiased);
            const double snr_v_bia = compute_snr_db(v_small, v_biased);
            std::printf("   Small-|V| SNR (std=%.3f): unbiased = %.2f dB vs 16x V-bias = %.2f dB (+%.2f dB)\n",
                        vstd, snr_v_unb, snr_v_bia, snr_v_bia - snr_v_unb);
            check(snr_v_bia > snr_v_unb + min_gain, "NVFP4 16x V-bias lifts small-|V| SNR out of E4M3 subnormals");
        }

        // Verify host_qsa_idx_fp8_encode subnormal & NaN/Inf safety (no 0.0 * (1/sc -> inf) -> NaN corruption)
        float sub_src[128] = {};
        sub_src[0] = 1e-38f;
        sub_src[33] = NAN;
        sub_src[65] = INFINITY;
        k::QsaIdxFp8Row sub_enc{};
        float sub_dec[128] = {};
        k::host_qsa_idx_fp8_encode(sub_src, sub_enc);
        k::host_qsa_idx_fp8_decode(sub_enc, sub_dec);
        bool finite_ok = true;
        for (int d = 0; d < 128; ++d) {
            if ((sub_enc.qs[d] & 0x7fu) == 0x7fu || !std::isfinite(sub_dec[d])) finite_ok = false;
        }
        check(finite_ok, "host_qsa_idx_fp8_encode emits zero NaNs on subnormal (1e-38) and non-finite inputs");

        // Verify 1M-context (pos = 1,048,576) float64 modulo-2*pi RoPE reduction matches double std::cos/sin to <5e-7
        k::RopeScaling sc_none{};
        sc_none.freq_base = 1e7;
        k::RopeScaling sc_yarn{};
        sc_yarn.type = k::RopeScalingType::YaRN;
        sc_yarn.freq_base = 1e7;
        sc_yarn.factor = 4.0;
        sc_yarn.orig_ctx = 262144.0;
        sc_yarn.ext_factor = 1.0;
        double worst_rope_1m = 0.0;
        for (const auto& sc : {sc_none, sc_yarn}) {
            const k::RopeAngles64 ra = k::rope_angles64(sc, 64);
            for (const int pos : {0, 1, -2049, 32768, 262144, 524287, 1048575, 1048576, 4194303, 4194304, 16777215}) {
                for (int pair = 0; pair < 32; ++pair) {
                    float c_got = 0.0f, s_got = 0.0f;
                    k::rope_pair_cs_d(pos, pair, ra, c_got, s_got);
                    const double ang_ref = (double) pos * k::rope_eff_freq_d(sc, 64, pair);
                    const float c_ref = (float) (std::cos(ang_ref) * (double) ra.mscale);
                    const float s_ref = (float) (std::sin(ang_ref) * (double) ra.mscale);
                    worst_rope_1m = std::max(worst_rope_1m, (double) std::fabs(c_got - c_ref));
                    worst_rope_1m = std::max(worst_rope_1m, (double) std::fabs(s_got - s_ref));
                }
            }
            for (int pair = 0; pair < 64; ++pair) {
                const double eff = k::rope_eff_freq_d(sc, 128, pair, 1e6);
                const k::RopeCyc4 cyc = k::rope_split_cyc4(eff);
                for (const int pos : {0, 1, -4097, 524287, 1048575, 1048576, 4194303, 16777215}) {
                    const float ang = k::rope_reduce_two_pi_cyc4(pos, cyc);
                    const double ang_ref = (double) pos * eff;
                    worst_rope_1m = std::max(worst_rope_1m, std::fabs((double) std::cos(ang) - std::cos(ang_ref)));
                    worst_rope_1m = std::max(worst_rope_1m, std::fabs((double) std::sin(ang) - std::sin(ang_ref)));
                }
            }
        }
        std::printf("   1M..16M RoPE pure-FP32 4-part range-reduction max |cos/sin err| vs double libm = %.3e\n", worst_rope_1m);
        check(worst_rope_1m < 5e-7, "1M..16M pure-FP32 4-part modulo-2*pi reduction agrees with float64 sin/cos within 5e-7");
    }

    // 4. Qwen4 channel-outlier & NVFP4-QAT KV reconstruction SNR
    {
        std::mt19937 rng(20261207);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int N_ROWS = 1024, D = 256;
        float chan_std[D];
        for (int d = 0; d < D; ++d) {
            chan_std[d] = (d % 32 == 3) ? 14.0f : (d % 16 == 7) ? 4.5f : 0.8f;
        }
        std::vector<float> raw((size_t) N_ROWS * D), nv4_deq(raw.size()), q4_unrot(raw.size());
        std::vector<float> qat_raw((size_t) N_ROWS * D), qat_nv4(raw.size()), qat_q4_rot(raw.size());
        for (int r = 0; r < N_ROWS; ++r) {
            float* rw = raw.data() + (size_t) r * D;
            for (int d = 0; d < D; ++d) rw[d] = nd(rng) * chan_std[d];
            k::row_nvfp4_256 qrow{};
            k::host_quantize_row_nvfp4_256(rw, qrow);
            k::host_dequantize_row_nvfp4_256(qrow, nv4_deq.data() + (size_t) r * D);
            quantize_dequantize_q4_0_256(rw, q4_unrot.data() + (size_t) r * D, false);

            float* qrw = qat_raw.data() + (size_t) r * D;
            for (int d = 0; d < D; ++d) {
                qrw[d] = nv4_deq[(size_t) r * D + d] + nd(rng) * 0.02f * chan_std[d];
            }
            k::row_nvfp4_256 qrow2{};
            k::host_quantize_row_nvfp4_256(qrw, qrow2);
            k::host_dequantize_row_nvfp4_256(qrow2, qat_nv4.data() + (size_t) r * D);
            quantize_dequantize_q4_0_256(qrw, qat_q4_rot.data() + (size_t) r * D, true);
        }
        const double snr_nv4 = compute_snr_db(raw, nv4_deq);
        const double snr_q4_unrot = compute_snr_db(raw, q4_unrot);
        const double snr_qat_nv4 = compute_snr_db(qat_raw, qat_nv4);
        const double snr_qat_q4_rot = compute_snr_db(qat_raw, qat_q4_rot);
        std::printf("   KV SNR (continuous outlier): unrotated NVFP4 = %.2f dB vs unrotated Q4_0 = %.2f dB (+%.2f dB)\n",
                    snr_nv4, snr_q4_unrot, snr_nv4 - snr_q4_unrot);
        std::printf("   KV SNR (NVFP4-QAT lattice):  unrotated NVFP4 = %.2f dB vs FWHT-rotated Q4_0 = %.2f dB (+%.2f dB)\n",
                    snr_qat_nv4, snr_qat_q4_rot, snr_qat_nv4 - snr_qat_q4_rot);
        check(snr_nv4 > snr_q4_unrot + 4.0,
              "unrotated NVFP4 beats unrotated Q4_0 by >4 dB on continuous channel-outlier K/V");
        check(snr_qat_nv4 > snr_qat_q4_rot + 6.0,
              "unrotated NVFP4 preserves NVFP4-QAT lattice by >6 dB over FWHT-rotated Q4_0");
    }

    // 5. 128K-context (32,768 blocks = 131,072 tokens) QSA ReLU sparse-indexer Top-512 block recall & mass
    //    for both IQ = 4 (qwen4exp real 4-head indexer: Qwen4-35B-A3B & Flash-Next) and IQ = 64 (wide multi-head).
    for (const int IQ : {4, 64}) {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int N_BLOCKS = 32768, TOP_B = 512, ID = 128, N_QUERIES = 8;
        float key_std[ID];
        for (int d = 0; d < ID; ++d) {
            key_std[d] = d < 64 ? 1.0f : ((d % 8 == 0) ? 9.5f : 0.6f);
        }
        std::vector<float> keys_f32((size_t) N_BLOCKS * ID), keys_fp8_deq((size_t) N_BLOCKS * ID);
        for (int b = 0; b < N_BLOCKS; ++b) {
            float* row = keys_f32.data() + (size_t) b * ID;
            const float boost = (b % 61 == 0) ? 1.8f : 1.0f;
            for (int d = 0; d < ID; ++d) row[d] = nd(rng) * key_std[d] * boost;
            k::QsaIdxFp8Row enc{};
            k::host_qsa_idx_fp8_encode(row, enc);
            k::host_qsa_idx_fp8_decode(enc, keys_fp8_deq.data() + (size_t) b * ID);
        }
        double total_recall = 0.0, total_mass_ratio = 0.0, sum_rel_err = 0.0;
        long rel_cnt = 0;
        for (int qi = 0; qi < N_QUERIES; ++qi) {
            std::vector<float> q((size_t) IQ * ID);
            for (auto& x : q) x = nd(rng) * 0.5f;
            std::vector<float> sc_f32(N_BLOCKS, 0.0f), sc_fp8(N_BLOCKS, 0.0f);
            for (int b = 0; b < N_BLOCKS; ++b) {
                const float* kf = keys_f32.data() + (size_t) b * ID;
                const float* k8 = keys_fp8_deq.data() + (size_t) b * ID;
                double sf = 0.0, s8 = 0.0;
                for (int h = 0; h < IQ; ++h) {
                    const float* qh = q.data() + (size_t) h * ID;
                    double df = 0.0, d8 = 0.0;
                    for (int d = 0; d < ID; ++d) {
                        df += (double) kf[d] * qh[d];
                        d8 += (double) k8[d] * qh[d];
                    }
                    if (df > 0.0) sf += df;
                    if (d8 > 0.0) s8 += d8;
                }
                sc_f32[b] = (float) sf;
                sc_fp8[b] = (float) s8;
                sum_rel_err += std::fabs(sf - s8) / std::max(1.0, std::fabs(sf));
                ++rel_cnt;
            }
            std::vector<int> idx_f32(N_BLOCKS), idx_fp8(N_BLOCKS);
            std::iota(idx_f32.begin(), idx_f32.end(), 0);
            std::iota(idx_fp8.begin(), idx_fp8.end(), 0);
            std::partial_sort(idx_f32.begin(), idx_f32.begin() + TOP_B, idx_f32.end(),
                              [&](int a, int b) { return sc_f32[a] > sc_f32[b]; });
            std::partial_sort(idx_fp8.begin(), idx_fp8.begin() + TOP_B, idx_fp8.end(),
                              [&](int a, int b) { return sc_fp8[a] > sc_fp8[b]; });
            std::vector<uint8_t> in_f32(N_BLOCKS, 0);
            double mass_f32 = 0.0, mass_fp8_true = 0.0;
            for (int i = 0; i < TOP_B; ++i) {
                in_f32[idx_f32[i]] = 1;
                mass_f32 += sc_f32[idx_f32[i]];
                mass_fp8_true += sc_f32[idx_fp8[i]];
            }
            int hits = 0;
            for (int i = 0; i < TOP_B; ++i) hits += in_f32[idx_fp8[i]];
            total_recall += (double) hits / TOP_B;
            total_mass_ratio += mass_fp8_true / mass_f32;
        }
        const double avg_recall = 100.0 * total_recall / N_QUERIES;
        const double avg_mass = 100.0 * total_mass_ratio / N_QUERIES;
        const double mean_rel_err = 100.0 * sum_rel_err / std::max(1L, rel_cnt);
        const double err_cap = IQ == 4 ? 2.5 : 1.0;
        std::printf("   128K QSA Indexer FP8 E4M3 (IQ=%2d, 144 B vs 512 B): Top-512 recall = %.2f%% | FP32 score mass retained = %.4f%% | mean rel err = %.3f%%\n",
                    IQ, avg_recall, avg_mass, mean_rel_err);
        check(avg_recall >= 97.5 && avg_mass >= 99.95 && mean_rel_err < err_cap,
              IQ == 4 ? "128K-context QsaIdxFp8Row (IQ=4 Qwen4) achieves >=97.5% exact recall, >=99.95% score mass retention, and <2.5% mean score error"
                      : "128K-context QsaIdxFp8Row (IQ=64) achieves >=97.5% exact recall, >=99.95% score mass retention, and <1.0% mean score error");
    }

    return g_fail == 0 ? 0 : 1;
}
