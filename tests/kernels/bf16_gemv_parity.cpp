// tests/kernels/bf16_gemv_parity.cpp - test for the BF16 GEMV, 2xBF16->FP32 MMA, and multi-row FP32 MMVF kernels.
//
// FIVE THINGS ARE CHECKED:
//   1. bf16_gemv & bf16_gemv_split (warp & split256) against a double-precision host reference over the same bf16 bits,
//      at both Qwen4-35B-A3B (2048-dim) and Flash-Next (2560-dim) shapes;
//   2. naive and split agree within 1e-5;
//   3. THE ACTIVATION CONTRACT IS OBSERVABLE (bf16 vs fp16 activation differs by > 1e-4);
//   4. Opt-in 2xBF16->FP32 MMA (`bf16_mma_fp32_cols`, force_enable=true) across [2048, 64/128/256/512/2048] and
//      [2560, 128/512] for ALL ncols = 1..16 (<1> tile for 1..8 and <2> tile for 9..16): every column bitwise equal to
//      its ncols=1 call, rel_l1 <= 5e-5 vs double-precision host reference, plus clean false refusal on non-64-aligned
//      shapes ([2048, 1/32/129], [2560, 48], [2016, 128]);
//   5. `bf16_gemv_fp32_mmvf_multi` & `bf16_gemv_fp32_mmvf_cols` across T = 1..16 (<N,4>, <N,8>, <N,2,12>, <N,2,16>,
//      <N,4,16> at n_out = 1, 32, 48, 129, 183, 184, 185, 512, 2048), both contiguous and strided ldx/ldy with poison
//      padding: every row bitwise equal to single-row `bf16_gemv_fp32_mmvf` and rel_l1 <= 1e-5 vs FP64 reference.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using basalt::kernels::bf16_from_f32;
using basalt::kernels::f32_from_bf16;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

/// The host reference, in DOUBLE, over the same bf16 bits.
void reference(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w, long long n_in, long long n_out,
               std::vector<float>& y) {
    y.assign((size_t) n_out, 0.0f);
    for (long long o = 0; o < n_out; ++o) {
        double acc = 0;
        for (long long i = 0; i < n_in; ++i)
            acc += (double) f32_from_bf16(x[(size_t) i]) * (double) f32_from_bf16(w[(size_t) (o * n_in + i)]);
        y[(size_t) o] = (float) acc;
    }
}

/// Host FP64 reference for FP32 activations x BF16 weights (`bf16_mma_fp32_cols` & `bf16_gemv_fp32_mmvf*`).
void reference_fp32_act(const float* x, long long ldx, const std::vector<uint16_t>& w, long long n_in, long long n_out,
                        int n_tok, std::vector<float>& y) {
    y.assign((size_t) n_tok * (size_t) n_out, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        const float* xt = x + (size_t) t * (size_t) ldx;
        for (long long o = 0; o < n_out; ++o) {
            double acc = 0.0;
            for (long long i = 0; i < n_in; ++i)
                acc += (double) xt[i] * (double) f32_from_bf16(w[(size_t) (o * n_in + i)]);
            y[(size_t) t * (size_t) n_out + (size_t) o] = (float) acc;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: bf16_gemv_parity [--selftest]\n"); return 2; }
    }
    int bad = 0;

    struct Shape { long long n_in, n_out; const char* what; };
    const Shape shapes[] = {
        {2048, 32,   "35B ssm_alpha.weight [2048, 32]"},
        {2048, 128,  "35B indexer.k_proj   [2048, 128]"},
        {2048, 2048, "35B ple_value        [2048, 2048]"},
        {2560, 48,   "ssm_alpha.weight     [2560, 48]"},
        {2560, 128,  "indexer.k_proj       [2560, 128]"},
        {2560, 512,  "indexer.q_proj       [2560, 512]"},
        {2560, 2560, "ple_value            [2560, 2560]"},
    };

    for (const Shape& s : shapes) {
        std::mt19937 rng(4242 + (unsigned) (s.n_in * 7 + s.n_out));
        std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> fx((size_t) s.n_in), fw((size_t) (s.n_in * s.n_out));
        for (auto& v : fx) v = g(rng);
        for (auto& v : fw) v = g(rng) * 0.05f;

        std::vector<uint16_t> x((size_t) s.n_in), w((size_t) (s.n_in * s.n_out));
        for (size_t i = 0; i < fx.size(); ++i) x[i] = bf16_from_f32(fx[i]);
        for (size_t i = 0; i < fw.size(); ++i) w[i] = bf16_from_f32(fw[i]);

        std::vector<float> want;
        reference(x, w, s.n_in, s.n_out, want);

        uint16_t *d_x = nullptr, *d_w = nullptr;
        float *d_y = nullptr;
        check(cudaMalloc(&d_x, x.size() * 2), "x");
        check(cudaMalloc(&d_w, w.size() * 2), "w");
        check(cudaMalloc(&d_y, (size_t) s.n_out * 4), "y");
        check(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "cx");
        check(cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "cw");

        std::vector<float> naive((size_t) s.n_out), warp((size_t) s.n_out), split((size_t) s.n_out);
        basalt::kernels::bf16_gemv(d_x, d_w, d_y, s.n_in, s.n_out, nullptr);
        check(cudaMemcpy(naive.data(), d_y, naive.size() * 4, cudaMemcpyDeviceToHost), "cy1");
        basalt::kernels::bf16_gemv_split(d_x, d_w, d_y, s.n_in, s.n_out, 32, nullptr);
        check(cudaMemcpy(warp.data(), d_y, warp.size() * 4, cudaMemcpyDeviceToHost), "cy2");
        basalt::kernels::bf16_gemv_split(d_x, d_w, d_y, s.n_in, s.n_out, 256, nullptr);
        check(cudaMemcpy(split.data(), d_y, split.size() * 4, cudaMemcpyDeviceToHost), "cy3");

        const double rn = rel_l1(want, naive), rw = rel_l1(want, warp), rs = rel_l1(want, split);
        std::printf("  %-34s naive %.2e  warp %.2e  split256 %.2e\n", s.what, rn, rw, rs);
        if (!(rn <= 1e-5 && rw <= 1e-5 && rs <= 1e-5)) { std::printf("    *** over 1e-5 ***\n"); ++bad; }

        {
            std::vector<float> fp16_as_f32((size_t) s.n_in);
            std::vector<uint16_t> x16((size_t) s.n_in);
            for (size_t i = 0; i < fx.size(); ++i) {
                x16[i] = basalt::kernels::f16_from_f32(fx[i]);
                fp16_as_f32[i] = basalt::kernels::f32_from_f16(x16[i]);
            }
            for (size_t i = 0; i < fp16_as_f32.size(); ++i) x[i] = bf16_from_f32(fp16_as_f32[i]);
            check(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "cx2");
            std::vector<float> rival((size_t) s.n_out);
            basalt::kernels::bf16_gemv(d_x, d_w, d_y, s.n_in, s.n_out, nullptr);
            check(cudaMemcpy(rival.data(), d_y, rival.size() * 4, cudaMemcpyDeviceToHost), "cy4");
            const double r = rel_l1(want, rival);
            const bool visible = r > 1e-4;
            std::printf("      %-30s %s (%.4f%% apart)\n", "bf16 vs fp16 activation",
                        visible ? "yes" : "*** NO ***", r * 100);
            if (!visible) ++bad;
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    }

    // ---- 4. Opt-in 2xBF16->FP32 MMA (`bf16_mma_fp32_cols`, force_enable=true):
    //         All ncols = 1..16 across 2048 & 2560 geometries (every column bitwise == solo ncols=1, rel_l1 <= 5e-5 vs FP64)
    //         plus clean false fallback on non-64-aligned shapes.
    int dev = 0, major = 0;
    check(cudaGetDevice(&dev), "get dev");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
    if (major >= 8) {
        constexpr int kMaxCols = 16;
        const Shape mma_shapes[] = {
            {2048, 64,   "[2048, 64]"},
            {2048, 128,  "[2048, 128]"},
            {2048, 256,  "[2048, 256]"},
            {2048, 512,  "[2048, 512]"},
            {2048, 2048, "[2048, 2048]"},
            {2560, 128,  "[2560, 128]"},
            {2560, 512,  "[2560, 512]"},
        };
        for (const Shape& ms : mma_shapes) {
            std::mt19937 rng(2026u + (unsigned) (ms.n_in * 13 + ms.n_out));
            std::normal_distribution<float> g(0.0f, 1.0f);
            std::vector<float> fx((size_t) (kMaxCols * ms.n_in));
            std::vector<uint16_t> w((size_t) (ms.n_in * ms.n_out));
            for (auto& v : fx) v = g(rng);
            for (auto& v : w) v = bf16_from_f32(g(rng) * 0.05f);
            float *d_fx = nullptr, *d_y1 = nullptr, *d_yn = nullptr;
            uint16_t* d_w = nullptr;
            check(cudaMalloc(&d_fx, fx.size() * 4), "mma fx");
            check(cudaMalloc(&d_w, w.size() * 2), "mma w");
            check(cudaMalloc(&d_y1, (size_t) ms.n_out * 4), "mma y1");
            check(cudaMalloc(&d_yn, (size_t) (kMaxCols * ms.n_out) * 4), "mma yn");
            check(cudaMemcpy(d_fx, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice), "mma cfx");
            check(cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "mma cw");

            std::vector<float> solo((size_t) (kMaxCols * ms.n_out));
            bool launched_all = true;
            for (int c = 0; c < kMaxCols; ++c) {
                if (!basalt::kernels::bf16_mma_fp32_cols(d_fx + (size_t) c * (size_t) ms.n_in, d_w, d_y1,
                                                         ms.n_in, ms.n_out, 1, nullptr, true)) {
                    launched_all = false;
                    break;
                }
                check(cudaMemcpy(solo.data() + (size_t) c * (size_t) ms.n_out, d_y1,
                                 (size_t) ms.n_out * 4, cudaMemcpyDeviceToHost), "mma solo");
            }
            std::vector<float> ref_all;
            reference_fp32_act(fx.data(), ms.n_in, w, ms.n_in, ms.n_out, kMaxCols, ref_all);
            const double r_mma = rel_l1(ref_all, solo);

            size_t col_diff = 0;
            for (int nc = 1; nc <= kMaxCols && launched_all; ++nc) {
                check(cudaMemset(d_yn, 0xa5, (size_t) (kMaxCols * ms.n_out) * 4), "mma poison");
                if (!basalt::kernels::bf16_mma_fp32_cols(d_fx, d_w, d_yn, ms.n_in, ms.n_out, nc, nullptr, true)) {
                    launched_all = false;
                    break;
                }
                std::vector<float> yn((size_t) (nc * ms.n_out));
                check(cudaMemcpy(yn.data(), d_yn, yn.size() * 4, cudaMemcpyDeviceToHost), "mma yn down");
                for (size_t idx = 0; idx < yn.size(); ++idx)
                    col_diff += std::memcmp(&yn[idx], &solo[idx], 4) != 0;
            }
            const bool ok = launched_all && col_diff == 0 && r_mma <= 5e-5;
            std::printf("  bf16_mma_fp32_cols %-14s rel_l1 %.2e  ncols=1..16 column invariance: %s (%zu diff)\n",
                        ms.what, r_mma, (launched_all && col_diff == 0) ? "bitwise" : "*** FAIL ***", col_diff);
            if (!ok) ++bad;
            cudaFree(d_fx); cudaFree(d_w); cudaFree(d_y1); cudaFree(d_yn);
        }

        // Non-64-aligned shapes must cleanly return false without touching destination or leaving a CUDA error.
        const Shape unaligned[] = {
            {2048, 1,   "[2048, 1]"},
            {2048, 32,  "[2048, 32]"},
            {2048, 129, "[2048, 129]"},
            {2560, 48,  "[2560, 48]"},
            {2016, 128, "[2016, 128]"},
        };
        float *d_ufx = nullptr, *d_uy = nullptr;
        uint16_t* d_uw = nullptr;
        check(cudaMalloc(&d_ufx, 16 * 2560 * 4), "ufx");
        check(cudaMalloc(&d_uw, 2560 * 256 * 2), "uw");
        check(cudaMalloc(&d_uy, 16 * 256 * 4), "uy");
        check(cudaMemset(d_uy, 0x5a, 16 * 256 * 4), "uy init");
        bool refused_cleanly = true;
        for (const Shape& us : unaligned) {
            for (int nc : {1, 8, 16}) {
                if (basalt::kernels::bf16_mma_fp32_cols(d_ufx, d_uw, d_uy, us.n_in, us.n_out, nc, nullptr, true))
                    refused_cleanly = false;
                if (cudaGetLastError() != cudaSuccess) refused_cleanly = false;
            }
        }
        std::vector<uint8_t> guard(256);
        check(cudaMemcpy(guard.data(), d_uy, guard.size(), cudaMemcpyDeviceToHost), "uy check");
        for (uint8_t b : guard) if (b != 0x5au) refused_cleanly = false;
        std::printf("  bf16_mma_fp32_cols unaligned fallback ([2048,1/32/129],[2560,48],[2016,128]): %s\n",
                    refused_cleanly ? "cleanly refused" : "*** FAIL ***");
        if (!refused_cleanly) ++bad;
        cudaFree(d_ufx); cudaFree(d_uw); cudaFree(d_uy);
    }

    // ---- 5. Multi-row FP32 MMVF (`bf16_gemv_fp32_mmvf_multi` & `bf16_gemv_fp32_mmvf_cols`):
    //         Exercises <N,4> (1..4), <N,8> (5..8), <N,2,12> (9..12), <N,2,16> (13..16 & n_out<184),
    //         and <N,4,16> (13..16 & n_out>=184), odd tail rows (1, 32, 48, 129, 183, 184, 185, 512, 2048),
    //         and strided ldx/ldy with poison sentinels.
    {
        constexpr int kMaxT = 16;
        const Shape mmvf_shapes[] = {
            {2048, 1,    "[2048, 1]"},
            {2048, 32,   "[2048, 32]"},
            {2048, 129,  "[2048, 129]"},
            {2048, 183,  "[2048, 183] (<184 NR=2)"},
            {2048, 184,  "[2048, 184] (>=184 NR=4)"},
            {2048, 185,  "[2048, 185] (NR=4 tail=1)"},
            {2048, 2048, "[2048, 2048]"},
            {2560, 48,   "[2560, 48]"},
            {2560, 512,  "[2560, 512]"},
        };
        for (const Shape& ms : mmvf_shapes) {
            std::mt19937 rng(7070u + (unsigned) (ms.n_in * 19 + ms.n_out));
            std::normal_distribution<float> g(0.0f, 1.0f);
            const long long ldx = ms.n_in + 16;   // even stride > n_in
            const long long ldy = ms.n_out + 7;   // unaligned output stride > n_out
            std::vector<float> fx_strided((size_t) (kMaxT * ldx), 12345.0f);
            std::vector<float> fx_contig((size_t) (kMaxT * ms.n_in));
            std::vector<uint16_t> w((size_t) (ms.n_in * ms.n_out));
            for (int t = 0; t < kMaxT; ++t)
                for (long long i = 0; i < ms.n_in; ++i) {
                    const float v = g(rng);
                    fx_strided[(size_t) (t * ldx + i)] = v;
                    fx_contig[(size_t) (t * ms.n_in + i)] = v;
                }
            for (auto& v : w) v = bf16_from_f32(g(rng) * 0.05f);

            float *d_xs = nullptr, *d_xc = nullptr, *d_y1 = nullptr, *d_ys = nullptr, *d_yc = nullptr;
            uint16_t* d_w = nullptr;
            check(cudaMalloc(&d_xs, fx_strided.size() * 4), "mmvf xs");
            check(cudaMalloc(&d_xc, fx_contig.size() * 4), "mmvf xc");
            check(cudaMalloc(&d_w, w.size() * 2), "mmvf w");
            check(cudaMalloc(&d_y1, (size_t) ms.n_out * 4), "mmvf y1");
            check(cudaMalloc(&d_ys, (size_t) (kMaxT * ldy) * 4), "mmvf ys");
            check(cudaMalloc(&d_yc, (size_t) (kMaxT * ms.n_out) * 4), "mmvf yc");
            check(cudaMemcpy(d_xs, fx_strided.data(), fx_strided.size() * 4, cudaMemcpyHostToDevice), "mmvf cxs");
            check(cudaMemcpy(d_xc, fx_contig.data(), fx_contig.size() * 4, cudaMemcpyHostToDevice), "mmvf cxc");
            check(cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "mmvf cw");

            std::vector<float> solo((size_t) (kMaxT * ms.n_out));
            for (int t = 0; t < kMaxT; ++t) {
                basalt::kernels::bf16_gemv_fp32_mmvf(d_xc + (size_t) (t * ms.n_in), d_w, d_y1, ms.n_in, ms.n_out, nullptr);
                check(cudaMemcpy(solo.data() + (size_t) (t * ms.n_out), d_y1, (size_t) ms.n_out * 4, cudaMemcpyDeviceToHost), "mmvf solo");
            }
            std::vector<float> ref_all;
            reference_fp32_act(fx_contig.data(), ms.n_in, w, ms.n_in, ms.n_out, kMaxT, ref_all);
            const double r_mmvf = rel_l1(ref_all, solo);

            size_t row_diff = 0, pad_clobber = 0;
            const uint32_t kPoison = 0xdeadbeefu;
            for (int nt = 1; nt <= kMaxT; ++nt) {
                std::vector<uint32_t> init_s((size_t) (kMaxT * ldy), kPoison);
                check(cudaMemcpy(d_ys, init_s.data(), init_s.size() * 4, cudaMemcpyHostToDevice), "poison ys");
                check(cudaMemset(d_yc, 0xee, (size_t) (kMaxT * ms.n_out) * 4), "poison yc");
                basalt::kernels::bf16_gemv_fp32_mmvf_multi(d_xs, ldx, d_w, d_ys, ldy, ms.n_in, ms.n_out, nt, nullptr);
                basalt::kernels::bf16_gemv_fp32_mmvf_cols(d_xc, d_w, d_yc, ms.n_in, ms.n_out, nt, nullptr);
                std::vector<float> ys((size_t) (kMaxT * ldy)), yc((size_t) (nt * ms.n_out));
                check(cudaMemcpy(ys.data(), d_ys, ys.size() * 4, cudaMemcpyDeviceToHost), "ys down");
                check(cudaMemcpy(yc.data(), d_yc, yc.size() * 4, cudaMemcpyDeviceToHost), "yc down");
                for (int t = 0; t < kMaxT; ++t) {
                    for (long long o = 0; o < ldy; ++o) {
                        const float got = ys[(size_t) (t * ldy + o)];
                        if (t < nt && o < ms.n_out) {
                            const float want = solo[(size_t) (t * ms.n_out + o)];
                            row_diff += std::memcmp(&got, &want, 4) != 0;
                            row_diff += std::memcmp(&yc[(size_t) (t * ms.n_out + o)], &want, 4) != 0;
                        } else {
                            uint32_t raw = 0;
                            std::memcpy(&raw, &got, 4);
                            pad_clobber += (raw != kPoison);
                        }
                    }
                }
            }
            const bool ok = row_diff == 0 && pad_clobber == 0 && r_mmvf <= 1e-5;
            std::printf("  bf16_gemv_fp32_mmvf_multi %-24s rel_l1 %.2e  T=1..16 & strided pad: %s (%zu diff, %zu clobber)\n",
                        ms.what, r_mmvf, (row_diff == 0 && pad_clobber == 0) ? "bitwise" : "*** FAIL ***",
                        row_diff, pad_clobber);
            if (!ok) ++bad;
            cudaFree(d_xs); cudaFree(d_xc); cudaFree(d_w); cudaFree(d_y1); cudaFree(d_ys); cudaFree(d_yc);
        }
    }

    std::printf("\nbf16_gemv: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("bf16_gemv_parity OK\n");
    return 0;
}
