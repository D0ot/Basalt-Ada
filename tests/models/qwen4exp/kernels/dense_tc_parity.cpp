// tests/models/qwen4exp/kernels/dense_tc_parity.cpp - dense_tc (DEC_DTC) against native_mmvq, CPU FP64, and its column contract.
//
//     build/dense_tc_parity [--bench]
//
// Random GGUF blocks and normal + edge activations, one q8_1 quantization shared by all paths, at both Flash-Next
// (2560-dim) and Qwen4-35B-A3B (2048-dim) projection shapes across all 9 quant types.  Checks:
//   - every column of a T-column dense_tc / dense_tc_pair call is bitwise equal to the same column of the 16-column call (T = 1..16);
//   - the error against native_mmvq's single-column outputs: max |diff| / max |ref| and RMS < 1e-3;
//   - an independent CPU FP64 reference (via artifact/dequant.hpp + ggml_get_type_traits for IQ3_S) across all 9 quant
//     formats and all T = 1..16 columns in both parity() and pair_parity();
//   - edge_scale_parity(): subnormal, signed-zero, and negative FP16 block scales + subnormal/zero/outlier activations.
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int type, n_in, n_out;
    int block_bytes;
    int scale_at[2];
};

const Case CASES[] = {
    {"qkv Q6_K", 14, 2560, 10240, 210, {208, -1}},
    {"qkv Q4_K", 12, 2560, 10240, 144, {0, 2}},
    {"qkv Q5_K", 13, 2560, 10240, 176, {0, 2}},
    {"qkv IQ4_XS", 23, 2560, 10240, 136, {0, -1}},
    {"z Q6_K", 14, 2560, 6144, 210, {208, -1}},
    {"z IQ4_XS", 23, 2560, 6144, 136, {0, -1}},
    {"z IQ3_S", 21, 2560, 6144, 110, {0, -1}},
    {"out Q6_K", 14, 6144, 2560, 210, {208, -1}},
    {"out IQ4_XS", 23, 6144, 2560, 136, {0, -1}},
    {"out Q4_K", 12, 6144, 2560, 144, {0, 2}},
    {"out Q5_K", 13, 6144, 2560, 176, {0, 2}},
    {"out IQ3_S", 21, 6144, 2560, 110, {0, -1}},
    {"q Q6_K", 14, 2560, 12288, 210, {208, -1}},
    {"kv Q6_K", 14, 2560, 512, 210, {208, -1}},
    {"tail Q4_K", 12, 1024, 1000, 144, {0, 2}},
    {"tail Q6_K", 14, 1536, 999, 210, {208, -1}},
    {"qkv Q3_K", 11, 2560, 10240, 110, {108, -1}},
    {"z Q3_K", 11, 2560, 6144, 110, {108, -1}},
    {"out Q3_K", 11, 6144, 2560, 110, {108, -1}},
    {"q Q3_K", 11, 2560, 12288, 110, {108, -1}},
    {"qkv Q2_0", 42, 2560, 10240, 18, {0, -1}},
    {"z Q2_0", 42, 2560, 6144, 18, {0, -1}},
    {"q Q2_0", 42, 2560, 12288, 18, {0, -1}},
    {"tail Q3_K", 11, 1536, 999, 110, {108, -1}},
    {"tail Q2_0", 42, 1024, 1000, 18, {0, -1}},
    {"qkv Q8_0", 8, 2560, 10240, 34, {0, -1}},
    {"z Q8_0", 8, 2560, 6144, 34, {0, -1}},
    {"out Q8_0", 8, 6144, 2560, 34, {0, -1}},
    {"q Q8_0", 8, 2560, 12288, 34, {0, -1}},
    {"kv Q8_0", 8, 2560, 512, 34, {0, -1}},
    {"tail Q8_0", 8, 1024, 1000, 34, {0, -1}},
    {"tail2 Q8_0", 8, 1536, 999, 34, {0, -1}},
    {"kv IQ3_S", 21, 6144, 512, 110, {0, -1}},
    {"qkv4 IQ4_NL", 20, 2048, 8192, 18, {0, -1}},
    {"z4 IQ4_NL", 20, 2048, 4096, 18, {0, -1}},
    {"out4 IQ4_NL", 20, 4096, 2048, 18, {0, -1}},
    {"tail IQ4_NL", 20, 1536, 999, 18, {0, -1}},
    {"z4 IQ3_S", 21, 2048, 4096, 110, {0, -1}},
    {"out4 IQ3_S", 21, 4096, 2048, 110, {0, -1}},
    // Qwen4-35B-A3B (n_embd=2048, G=8 -> attn_q/qkv 2048x8192, ssm_z 2048x4096, attn_kv 2048x512, out 4096x2048)
    {"q4 Q4_K", 12, 2048, 8192, 144, {0, 2}},
    {"q4 Q5_K", 13, 2048, 8192, 176, {0, 2}},
    {"q4 Q6_K", 14, 2048, 8192, 210, {208, -1}},
    {"q4 IQ4_XS", 23, 2048, 8192, 136, {0, -1}},
    {"q4 Q8_0", 8, 2048, 8192, 34, {0, -1}},
    {"kv4 Q6_K", 14, 2048, 512, 210, {208, -1}},
    {"kv4 Q8_0", 8, 2048, 512, 34, {0, -1}},
    {"out4 Q4_K", 12, 4096, 2048, 144, {0, 2}},
    {"out4 Q5_K", 13, 4096, 2048, 176, {0, 2}},
    {"out4 Q6_K", 14, 4096, 2048, 210, {208, -1}},
    {"out4 IQ4_XS", 23, 4096, 2048, 136, {0, -1}},
    {"out4 Q8_0", 8, 4096, 2048, 34, {0, -1}},
    {"q4 Q3_K", 11, 2048, 8192, 110, {108, -1}},
    {"z4 Q3_K", 11, 2048, 4096, 110, {108, -1}},
    {"out4 Q3_K", 11, 4096, 2048, 110, {108, -1}},
    {"q4 Q2_0", 42, 2048, 8192, 18, {0, -1}},
    {"z4 Q2_0", 42, 2048, 4096, 18, {0, -1}},
    {"out4 Q2_0", 42, 4096, 2048, 18, {0, -1}},
};

const Case& case_by_name(const char* want) {
    for (const Case& c : CASES) {
        if (std::strcmp(c.name, want) == 0) return c;
    }
    std::fprintf(stderr, "dense_tc_parity: unknown case name '%s'\n", want);
    std::abort();
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

uint16_t edge_half(std::mt19937& rng, std::size_t idx) {
    switch (idx % 8) {
    case 0: return 0x0000u;                                  // +0.0
    case 1: return 0x8000u;                                  // -0.0
    case 2: return 0x0001u;                                  // smallest +subnormal
    case 3: return 0x8001u;                                  // smallest -subnormal
    case 4: return (uint16_t) (1u + (rng() % 0x03feu));      // random +subnormal
    case 5: return (uint16_t) (0x8000u | (1u + (rng() % 0x03feu))); // random -subnormal
    case 6: return 0x03ffu;                                  // largest +subnormal
    default: return sane_half(rng);                          // normal scale
    }
}

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

std::vector<uint8_t> make_weights(const Case& c, std::mt19937& rng, bool edge_scales = false) {
    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const std::size_t nb = wbytes / (std::size_t) c.block_bytes;
    for (std::size_t k = 0; k < nb; ++k)
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            const int at = c.scale_at[s_idx];
            if (at >= 0) {
                const uint16_t h = edge_scales ? edge_half(rng, k * 2 + (std::size_t) s_idx) : sane_half(rng);
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
        }
    return w;
}

void dequantize_weight_row(int type, const uint8_t* row_bytes, int n_in, float* out) {
    switch (type) {
    case 8:
        for (int b = 0; b < n_in / 32; ++b) basalt::dequantize_q8_0(row_bytes + (std::size_t) b * 34, out + b * 32);
        return;
    case 20:
        for (int b = 0; b < n_in / 32; ++b) basalt::dequantize_iq4_nl(row_bytes + (std::size_t) b * 18, out + b * 32);
        return;
    case 42:
        for (int b = 0; b < n_in / 64; ++b) basalt::dequantize_q2_0(row_bytes + (std::size_t) b * 18, out + b * 64);
        return;
    case 11:
        for (int b = 0; b < n_in / 256; ++b) basalt::dequantize_q3_K(row_bytes + (std::size_t) b * 110, out + b * 256);
        return;
    case 12:
        for (int b = 0; b < n_in / 256; ++b) basalt::dequantize_q4_K(row_bytes + (std::size_t) b * 144, out + b * 256);
        return;
    case 13:
        for (int b = 0; b < n_in / 256; ++b) basalt::dequantize_q5_K(row_bytes + (std::size_t) b * 176, out + b * 256);
        return;
    case 14:
        for (int b = 0; b < n_in / 256; ++b) basalt::dequantize_q6_K(row_bytes + (std::size_t) b * 210, out + b * 256);
        return;
    case 23:
        for (int b = 0; b < n_in / 256; ++b) basalt::dequantize_iq4_xs(row_bytes + (std::size_t) b * 136, out + b * 256);
        return;
    case 21: {
        const auto* tr = ggml_get_type_traits(GGML_TYPE_IQ3_S);
        tr->to_float(row_bytes, out, n_in);
        return;
    }
    default:
        std::fprintf(stderr, "unsupported quant type %d in cpu_ref_fp64\n", type);
        std::exit(2);
    }
}

// Unified float64 CPU reference across ALL 9 quant types from the exact same q8_1 columns.
std::vector<double> cpu_ref_fp64(const Case& c, const std::vector<uint8_t>& w, const std::vector<uint8_t>& xq, int cols) {
    const int nb32 = c.n_in / 32;
    const std::size_t qcol = (std::size_t) nb32 * 36;
    const std::size_t row_bytes = w.size() / (std::size_t) c.n_out;
    std::vector<double> x_deq((std::size_t) cols * c.n_in);
    for (int j = 0; j < cols; ++j)
        for (int b = 0; b < nb32; ++b) {
            const uint8_t* xb = &xq[(std::size_t) j * qcol + (std::size_t) b * 36];
            const double dx = (double) basalt::fp16_to_fp32(basalt::read_u16(xb));
            for (int k = 0; k < 32; ++k)
                x_deq[(std::size_t) j * c.n_in + b * 32 + k] = dx * (double) (int8_t) xb[4 + k];
        }
    std::vector<float> w_row((std::size_t) c.n_in);
    std::vector<double> y((std::size_t) cols * c.n_out);
    for (int r = 0; r < c.n_out; ++r) {
        dequantize_weight_row(c.type, w.data() + (std::size_t) r * row_bytes, c.n_in, w_row.data());
        for (int j = 0; j < cols; ++j) {
            const double* xj = x_deq.data() + (std::size_t) j * c.n_in;
            double sum = 0.0;
            for (int i = 0; i < c.n_in; ++i) sum += (double) w_row[(std::size_t) i] * xj[i];
            y[(std::size_t) j * c.n_out + r] = sum;
        }
    }
    return y;
}

bool check_against_fp64(const Case& c, const std::vector<uint8_t>& w, const void* d_xq, std::size_t qcol,
                        const float* got_all_t, const float* g16, const float* ref_native, int TM, const char* tag) {
    std::vector<uint8_t> xh(qcol * (std::size_t) TM);
    cudaMemcpy(xh.data(), d_xq, xh.size(), cudaMemcpyDeviceToHost);
    const std::vector<double> ex = cpu_ref_fp64(c, w, xh, TM);
    double dd = 0.0, dn = 0.0, rr = 0.0, mx = 0.0;
    for (std::size_t i = 0; i < ex.size(); ++i) {
        dd += ((double) g16[i] - ex[i]) * ((double) g16[i] - ex[i]);
        dn += ((double) ref_native[i] - ex[i]) * ((double) ref_native[i] - ex[i]);
        rr += ex[i] * ex[i];
        mx = std::max(mx, std::fabs(ex[i]));
    }
    const double rd = (rr > 0.0) ? std::sqrt(dd / rr) : std::sqrt(dd);
    const double rn = (rr > 0.0) ? std::sqrt(dn / rr) : std::sqrt(dn);
    double tmax = 0.0;
    for (int T = 1; T <= TM; ++T)
        for (int j = 0; j < T; ++j)
            for (int r = 0; r < c.n_out; ++r)
                tmax = std::max(tmax, std::fabs((double) got_all_t[((std::size_t) T * TM + j) * c.n_out + r] -
                                                ex[(std::size_t) j * c.n_out + r]));
    const double rms_lim = (c.type == 8 || c.type == 20) ? 1e-5 : 5e-5;
    const double abs_lim = ((c.type == 8 || c.type == 20) ? 1e-4 : 5e-4) * mx + 1e-30;
    const bool ok = (mx == 0.0) ? (tmax <= 1e-30) : (rd < rms_lim && tmax <= abs_lim);
    if (!ok || c.type == 8 || c.type == 20) {
        std::printf("   %s %s float64: dense_tc rms %.3e  native_mmvq rms %.3e  worst |d| over T=1..%d %.3e  %s\n",
                    tag, c.name, rd, rn, TM, tmax, ok ? "PASS" : "FAIL");
    }
    return ok;
}

bool parity(const Case& c, cudaStream_t s) {
    constexpr int TM = 16;
    std::mt19937 rng(777u + (unsigned) c.type * 31u + (unsigned) c.n_out);
    const std::vector<uint8_t> w = make_weights(c, rng);
    std::vector<float> x((std::size_t) TM * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);
    void *dw = nullptr, *xq = nullptr;
    float *dx = nullptr, *yref = nullptr, *yt = nullptr;
    const std::size_t ybytes = (std::size_t) TM * c.n_out * 4;
    if (!ck(cudaMalloc(&dw, w.size()), "malloc") || !ck(cudaMalloc(&xq, qcol * TM), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&yref, ybytes), "malloc") ||
        !ck(cudaMalloc(&yt, ybytes * (TM + 1)), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    if (c.type == 21 && !basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, dw)) {
        std::printf("%-12s %5d x %5d  skipped: shape outside the one-tile path on this device\n", c.name, c.n_in, c.n_out);
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
        return true;
    }
    cudaDeviceSynchronize();
    basalt::kernels::native_quantize_q8_1(dx, xq, c.n_in, TM, s);
    for (int j = 0; j < TM; ++j)
        basalt::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + j * qcol, yref + (std::size_t) j * c.n_out,
                                     c.n_in, c.n_out, 1, s);
    cudaMemsetAsync(yt, 0xff, ybytes * (TM + 1), s);
    for (int T = 1; T <= TM; ++T)
        basalt::kernels::dense_tc(c.type, dw, xq, yt + (std::size_t) T * TM * c.n_out, c.n_in, c.n_out, T, s);
    if (!ck(cudaStreamSynchronize(s), "run")) return false;
    std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
    cudaMemcpy(ref.data(), yref, ybytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), yt, got.size() * 4, cudaMemcpyDeviceToHost);
    long long bits = 0, nonfinite = 0;
    const float* g16 = got.data() + (std::size_t) TM * TM * c.n_out;
    for (int T = 1; T <= TM; ++T)
        for (int j = 0; j < T; ++j)
            for (int r = 0; r < c.n_out; ++r) {
                const float a = got[((std::size_t) T * TM + j) * c.n_out + r], b = g16[(std::size_t) j * c.n_out + r];
                if (std::memcmp(&a, &b, 4) != 0) ++bits;
                if (!std::isfinite(a)) ++nonfinite;
            }
    double maxd = 0, maxr = 0, sd = 0, sr = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) g16[i] - (double) ref[i]);
        maxd = std::max(maxd, d);
        maxr = std::max(maxr, std::fabs((double) ref[i]));
        sd += d * d;
        sr += (double) ref[i] * ref[i];
    }
    const double rms = std::sqrt(sd / std::max(sr, 1e-300));
    bool ok = bits == 0 && nonfinite == 0 && rms < 1e-3;
    ok = check_against_fp64(c, w, xq, qcol, got.data(), g16, ref.data(), TM, "single") && ok;
    std::printf("%-12s %5d x %5d  T-columns bitwise: %s (%lld diff, %lld nonfinite)  vs native: max|d|/max|ref| "
                "%.3e  rms %.3e  %s\n",
                c.name, c.n_in, c.n_out, bits == 0 ? "yes" : "NO", bits, nonfinite, maxd / std::max(maxr, 1e-30), rms,
                ok ? "PASS" : "FAIL");
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
    return ok;
}

// Edge-scale & extreme-activation check across all 9 quant formats: subnormal/signed-zero/negative FP16 block scales,
// plus columns with all-zero, IEEE FP32 subnormal, extreme dynamic-range outlier (1e4 next to 1e-4), and negative spikes.
bool edge_scale_parity(cudaStream_t s) {
    const Case edge_cases[] = {
        {"edge Q8_0", 8, 1024, 257, 34, {0, -1}},
        {"edge Q2_0", 42, 1024, 257, 18, {0, -1}},
        {"edge IQ4_NL", 20, 1024, 257, 18, {0, -1}},
        {"edge Q3_K", 11, 1024, 257, 110, {108, -1}},
        {"edge Q4_K", 12, 1024, 257, 144, {0, 2}},
        {"edge Q5_K", 13, 1024, 257, 176, {0, 2}},
        {"edge Q6_K", 14, 1024, 257, 210, {208, -1}},
        {"edge IQ4_XS", 23, 1024, 257, 136, {0, -1}},
        {"edge IQ3_S", 21, 1024, 256, 110, {0, -1}},
    };
    constexpr int TM = 16;
    bool all_ok = true;
    for (const Case& c : edge_cases) {
        std::mt19937 rng(9001u + (unsigned) c.type * 17u);
        const std::vector<uint8_t> w = make_weights(c, rng, true);
        std::vector<float> x((std::size_t) TM * c.n_in, 0.0f);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int col = 0; col < TM; ++col) {
            float* xc = x.data() + (std::size_t) col * c.n_in;
            if (col == 0) {
                // all +0.0 and -0.0
                for (int i = 0; i < c.n_in; ++i) xc[i] = (i & 1) ? -0.0f : 0.0f;
            } else if (col == 1) {
                // IEEE FP32 subnormals
                for (int i = 0; i < c.n_in; ++i) {
                    const uint32_t raw = ((uint32_t) (i & 1) << 31) | (1u + (uint32_t) (i % 4095));
                    std::memcpy(&xc[i], &raw, 4);
                }
            } else if (col == 2) {
                // Outlier channel (1e4) drowning 1e-4 neighbors inside 32-element Q8_1 blocks
                for (int i = 0; i < c.n_in; ++i) xc[i] = (i % 32 == 7) ? 1.0e4f : -1.0e-4f * (float) ((i % 5) + 1);
            } else {
                for (int i = 0; i < c.n_in; ++i) xc[i] = nd(rng) * ((col & 1) ? 50.0f : 1.0e-3f);
            }
        }
        const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);
        const std::size_t ybytes = (std::size_t) TM * c.n_out * 4;
        void *dw = nullptr, *xq = nullptr;
        float *dx = nullptr, *yref = nullptr, *yt = nullptr;
        if (!ck(cudaMalloc(&dw, w.size()), "edge dw") || !ck(cudaMalloc(&xq, qcol * TM), "edge xq") ||
            !ck(cudaMalloc(&dx, x.size() * 4), "edge dx") || !ck(cudaMalloc(&yref, ybytes), "edge yref") ||
            !ck(cudaMalloc(&yt, ybytes * (TM + 1)), "edge yt"))
            return false;
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        if (c.type == 21 && !basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, dw)) {
            cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
            continue;
        }
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, c.n_in, TM, s);
        for (int j = 0; j < TM; ++j)
            basalt::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + j * qcol, yref + (std::size_t) j * c.n_out,
                                         c.n_in, c.n_out, 1, s);
        cudaMemsetAsync(yt, 0xff, ybytes * (TM + 1), s);
        for (int T = 1; T <= TM; ++T)
            basalt::kernels::dense_tc(c.type, dw, xq, yt + (std::size_t) T * TM * c.n_out, c.n_in, c.n_out, T, s);
        if (!ck(cudaStreamSynchronize(s), "edge sync")) return false;
        std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
        cudaMemcpy(ref.data(), yref, ybytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), yt, got.size() * 4, cudaMemcpyDeviceToHost);
        long long bits = 0, nonfinite = 0;
        const float* g16 = got.data() + (std::size_t) TM * TM * c.n_out;
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                for (int r = 0; r < c.n_out; ++r) {
                    const float a = got[((std::size_t) T * TM + j) * c.n_out + r], b = g16[(std::size_t) j * c.n_out + r];
                    if (std::memcmp(&a, &b, 4) != 0) ++bits;
                    if (!std::isfinite(a)) ++nonfinite;
                }
        bool ok = bits == 0 && nonfinite == 0;
        ok = check_against_fp64(c, w, xq, qcol, got.data(), g16, ref.data(), TM, "edge") && ok;
        std::printf("%-12s %5d x %5d  subnormal/zero/outlier T=1..16 bitwise: %s (%lld diff, %lld nonfinite)  %s\n",
                    c.name, c.n_in, c.n_out, bits == 0 ? "yes" : "NO", bits, nonfinite, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
    }
    return all_ok;
}

// dense_tc_pair of a qkv and a z case: each output's T columns bitwise equal to the 16-column call, and its error
// against both native_mmvq and CPU FP64
bool pair_parity(const Case& a, const Case& b, cudaStream_t s) {
    if (a.n_in != b.n_in) { std::fprintf(stderr, "pair n_in mismatch: %s vs %s\n", a.name, b.name); return false; }
    constexpr int TM = 16;
    std::mt19937 rng(4242u + (unsigned) a.type * 7u + (unsigned) b.type);
    const std::vector<uint8_t> wa = make_weights(a, rng), wb = make_weights(b, rng);
    std::vector<float> x((std::size_t) TM * a.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(a.n_in, 1);
    void *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ra = nullptr, *rb = nullptr, *ya = nullptr, *yb = nullptr;
    cudaMalloc(&dwa, wa.size()); cudaMalloc(&dwb, wb.size()); cudaMalloc(&xq, qcol * TM);
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&ra, (std::size_t) TM * a.n_out * 4); cudaMalloc(&rb, (std::size_t) TM * b.n_out * 4);
    cudaMalloc(&ya, (std::size_t) (TM + 1) * TM * a.n_out * 4); cudaMalloc(&yb, (std::size_t) (TM + 1) * TM * b.n_out * 4);
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, TM, s);
    for (int j = 0; j < TM; ++j) {
        basalt::kernels::native_mmvq(a.type, dwa, (const uint8_t*) xq + j * qcol, ra + (std::size_t) j * a.n_out, a.n_in,
                                     a.n_out, 1, s);
        basalt::kernels::native_mmvq(b.type, dwb, (const uint8_t*) xq + j * qcol, rb + (std::size_t) j * b.n_out, b.n_in,
                                     b.n_out, 1, s);
    }
    for (int T = 1; T <= TM; ++T)
        basalt::kernels::dense_tc_pair(a.type, dwa, ya + (std::size_t) T * TM * a.n_out, a.n_out, b.type, dwb,
                                       yb + (std::size_t) T * TM * b.n_out, b.n_out, xq, a.n_in, T, s);
    if (!ck(cudaStreamSynchronize(s), "pair run")) return false;
    bool ok = true;
    for (int m = 0; m < 2; ++m) {
        const Case& c = m == 0 ? a : b;
        const std::vector<uint8_t>& wc = m == 0 ? wa : wb;
        float* dy = m == 0 ? ya : yb;
        float* dr = m == 0 ? ra : rb;
        std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        long long bits = 0;
        const float* g16 = got.data() + (std::size_t) TM * TM * c.n_out;
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                for (int r = 0; r < c.n_out; ++r)
                    if (std::memcmp(&got[((std::size_t) T * TM + j) * c.n_out + r], &g16[(std::size_t) j * c.n_out + r], 4))
                        ++bits;
        double maxd = 0, maxr = 0, sd = 0, sr = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) g16[i] - (double) ref[i]);
            maxd = std::max(maxd, d);
            maxr = std::max(maxr, std::fabs((double) ref[i]));
            sd += d * d;
            sr += (double) ref[i] * ref[i];
        }
        const double rms = std::sqrt(sd / std::max(sr, 1e-300));
        bool k = bits == 0 && rms < 1e-3;
        if (c.type != 21 || basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, m == 0 ? dwa : dwb))
            k = check_against_fp64(c, wc, xq, qcol, got.data(), g16, ref.data(), TM, "pair") && k;
        uint64_t h = 1469598103934665603ull;   // FNV-1a of the 16-column output
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(g16);
        for (std::size_t i = 0; i < (std::size_t) TM * c.n_out * 4; ++i) h = (h ^ hb[i]) * 1099511628211ull;
        std::printf("pair %-10s + %-10s [%d] T-columns bitwise: %s (%lld)  vs native: max|d|/max|ref| %.3e  rms %.3e  "
                    "hash %016llx  %s\n",
                    a.name, b.name, m, bits == 0 ? "yes" : "NO", bits, maxd / std::max(maxr, 1e-30), rms,
                    (unsigned long long) h, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ra); cudaFree(rb); cudaFree(ya); cudaFree(yb);
    return ok;
}

// µs per call: NL calls on NL distinct weight copies (> L2), captured once as a graph, best of `reps` replays
template<typename F>
double time_graph(F&& call, int NL, cudaStream_t s, int reps = 7) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    {
        basalt::kernels::PdlScope ps(true);   // with PDL=1, as the verify graphs launch them
        for (int l = 0; l < NL; ++l) call(l);
    }
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaGraphLaunch(ge, s);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0, s);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float m = 0;
        cudaEventElapsedTime(&m, e0, e1);
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 1000.0 * ms[ms.size() / 2] / NL;
}

// --bench-cases NAMES (comma-separated substrings) picks the cases; --bench-warm replays one weight copy (L2-warm)
void bench(cudaStream_t s, const char* pick, bool warm) {
    std::vector<const Case*> sel;
    for (const Case& c : CASES) {
        bool on = pick == nullptr ? (&c == &case_by_name("qkv Q6_K") || &c == &case_by_name("qkv Q4_K") || &c == &case_by_name("qkv IQ4_XS") || &c == &case_by_name("z Q6_K") || &c == &case_by_name("out Q6_K") || &c == &case_by_name("q Q6_K")) : false;
        if (pick != nullptr) {
            std::string all(pick), name(c.name);
            for (std::size_t a = 0; a <= all.size();) {
                std::size_t b = all.find(',', a);
                if (b == std::string::npos) b = all.size();
                if (b > a && name.find(all.substr(a, b - a)) != std::string::npos) on = true;
                a = b + 1;
            }
        }
        if (on) sel.push_back(&c);
    }
    std::printf("\nbench: us per call (median of 7 graph replays), GB/s of the weight bytes%s\n", warm ? ", L2-warm" : "");
    for (const Case* c : sel) {
        const std::size_t wb = basalt::kernels::native_mmvq_weight_bytes(c->type, c->n_in, c->n_out);
        const int NL = warm ? 16 : (int) std::max<std::size_t>(8, (400u << 20) / wb);
        std::mt19937 rng(99u);
        const std::vector<uint8_t> w = make_weights(*c, rng);
        uint8_t* dw = nullptr;
        void* xq = nullptr;
        float *dx = nullptr, *y = nullptr;
        cudaMalloc(&dw, wb * NL);
        for (int l = 0; l < (warm ? 1 : NL); ++l) cudaMemcpy(dw + wb * l, w.data(), wb, cudaMemcpyHostToDevice);
        cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(c->n_in, 16));
        cudaMalloc(&dx, (std::size_t) 16 * c->n_in * 4);
        cudaMalloc(&y, (std::size_t) 16 * c->n_out * 4);
        std::vector<float> x((std::size_t) 16 * c->n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, c->n_in, 16, s);
        std::printf("%-12s %5d x %5d  %.1f MB  floor %.2f us at 1.79 TB/s\n", c->name, c->n_in, c->n_out, wb / 1e6,
                    wb / 1.79e6);
        std::printf("   T   native us   GB/s   dtc us   GB/s   speedup\n");
        for (int T = 1; T <= 16; ++T) {
            const double tn = time_graph([&](int l) {
                basalt::kernels::native_mmvq(c->type, dw + wb * (warm ? 0 : l), xq, y, c->n_in, c->n_out, T, s);
            }, NL, s);
            const double td = time_graph([&](int l) {
                basalt::kernels::dense_tc(c->type, dw + wb * (warm ? 0 : l), xq, y, c->n_in, c->n_out, T, s);
            }, NL, s);
            std::printf("  %2d  %8.2f %7.0f %8.2f %7.0f   %.2fx\n", T, tn, wb / tn / 1e3, td, wb / td / 1e3, tn / td);
        }
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y);
    }
}

// --bench-pair: dense_tc_pair of qkv + z against dense_tc qkv then native z, L2-cold (--bench-warm: L2-warm)
void bench_pair(cudaStream_t s, bool warm) {
    const char* const pairs[][2] = {{"qkv Q6_K", "z IQ3_S"}, {"qkv Q4_K", "z IQ4_XS"}, {"qkv IQ4_XS", "z IQ4_XS"}, {"qkv Q6_K", "z Q6_K"}, {"qkv Q4_K", "z IQ3_S"}, {"qkv IQ4_XS", "z IQ3_S"}, {"qkv Q8_0", "z Q8_0"}};
    std::printf("\npair bench: us per call (median of 7 graph replays)\n");
    for (const auto& pr : pairs) {
        const Case &a = case_by_name(pr[0]), &b = case_by_name(pr[1]);
        const std::size_t wba = basalt::kernels::native_mmvq_weight_bytes(a.type, a.n_in, a.n_out);
        const std::size_t wbb = basalt::kernels::native_mmvq_weight_bytes(b.type, b.n_in, b.n_out);
        const std::size_t wb = ((wba + 255) & ~(std::size_t) 255) + ((wbb + 255) & ~(std::size_t) 255);
        const int NL = warm ? 16 : (int) std::max<std::size_t>(8, (400u << 20) / wb), NW = warm ? 1 : NL;
        std::mt19937 rng(5u);
        const std::vector<uint8_t> w0 = make_weights(a, rng), w1 = make_weights(b, rng);
        uint8_t* dw = nullptr;
        void* xq = nullptr;
        float *dx = nullptr, *y0 = nullptr, *y1 = nullptr;
        cudaMalloc(&dw, wb * NW);
        const std::size_t off1 = (wba + 255) & ~(std::size_t) 255;
        for (int l = 0; l < NW; ++l) {
            cudaMemcpy(dw + wb * l, w0.data(), wba, cudaMemcpyHostToDevice);
            cudaMemcpy(dw + wb * l + off1, w1.data(), wbb, cudaMemcpyHostToDevice);
        }
        cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(a.n_in, 16));
        cudaMalloc(&dx, (std::size_t) 16 * a.n_in * 4);
        cudaMalloc(&y0, (std::size_t) 16 * a.n_out * 4);
        cudaMalloc(&y1, (std::size_t) 16 * b.n_out * 4);
        std::vector<float> x((std::size_t) 16 * a.n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, 16, s);
        std::printf("%-10s + %-10s %.1f MB  floor %.2f us at 1.79 TB/s\n   T   serial us   pair us   GB/s\n", a.name,
                    b.name, (wba + wbb) / 1e6, (wba + wbb) / 1.79e6);
        for (int T : {1, 2, 4, 8, 12, 16}) {
            const double ts = time_graph([&](int l0) {
                const int l = warm ? 0 : l0;
                basalt::kernels::dense_tc(a.type, dw + wb * l, xq, y0, a.n_in, a.n_out, T, s);
                basalt::kernels::native_mmvq(b.type, dw + wb * l + off1, xq, y1, b.n_in, b.n_out, T, s);
            }, NL, s);
            const double tp = time_graph([&](int l0) {
                const int l = warm ? 0 : l0;
                basalt::kernels::dense_tc_pair(a.type, dw + wb * l, y0, a.n_out, b.type, dw + wb * l + off1, y1, b.n_out,
                                               xq, a.n_in, T, s);
            }, NL, s);
            std::printf("  %2d  %8.2f  %8.2f  %6.0f\n", T, ts, tp, (wba + wbb) / tp / 1e3);
        }
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y0); cudaFree(y1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) {
        std::printf("dense_tc needs sm_80+; skipped\n");
        return 77;
    }
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    bool only_bench = false, run_bench = false, pair_only = false, bench_pair_on = false, warm = false;
    const char* pick = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench-only") only_bench = run_bench = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--pair-only") pair_only = true;
        else if (a == "--bench-pair") bench_pair_on = true;
        else if (a == "--bench-warm") warm = true;
        else if (a == "--bench-cases" && i + 1 < argc) pick = argv[++i];
        else {
            std::printf("usage: dense_tc_parity [--bench | --bench-only] [--bench-cases NAMES] [--bench-warm] "
                        "[--bench-pair] [--pair-only]\n");
            return 2;
        }
    }
    bool ok = true;
    if (!only_bench) {
        if (!pair_only) {
            for (const Case& c : CASES)
                ok = parity(c, s) && ok;
            ok = edge_scale_parity(s) && ok;
        }
        const char* const pairs[][2] = {
            {"qkv Q6_K", "z IQ3_S"}, {"qkv Q4_K", "z IQ4_XS"}, {"qkv Q5_K", "z Q6_K"}, {"qkv IQ4_XS", "z IQ3_S"}, {"qkv Q6_K", "z IQ4_XS"}, {"qkv Q3_K", "z Q3_K"}, {"qkv IQ4_XS", "z Q3_K"}, {"qkv Q2_0", "z Q2_0"}, {"qkv Q3_K", "z Q2_0"}, {"qkv Q4_K", "z Q3_K"},
            {"qkv Q2_0", "z Q3_K"}, {"qkv Q8_0", "z Q8_0"}, {"qkv Q8_0", "z Q6_K"}, {"qkv Q6_K", "z Q8_0"}, {"qkv4 IQ4_NL", "z4 IQ4_NL"}, {"qkv4 IQ4_NL", "z4 IQ3_S"}, {"q4 Q3_K", "z4 Q3_K"}, {"q4 Q2_0", "z4 Q2_0"}, {"q4 Q6_K", "z4 IQ3_S"}
        };
        for (const auto& pr : pairs) ok = pair_parity(case_by_name(pr[0]), case_by_name(pr[1]), s) && ok;
    }
    if (run_bench) {
        if (bench_pair_on) bench_pair(s, warm);
        else bench(s, pick, warm);
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
