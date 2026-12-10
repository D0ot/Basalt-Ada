// route_window_parity - the verify window's batched routing against the per-token calls, bit for bit.
//
// `moe_route_window` replaces n per-token (projection + top-k) pairs by one multi-column BF16 projection and one
// n-token top-k.  Speculative decoding is exact only if a token's route does not depend on how many tokens share
// its window, so both batched kernels must equal their one-token forms exactly - this checks that on random data
// shaped like the router (2560 -> 256, top-10) and like the shared-expert gate (2560 -> 1).
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
uint16_t bf16(float f) { uint32_t i; std::memcpy(&i, &f, 4); return (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16); }
}  // namespace

int main() {
    const int N = 2560, E = 256, K = 10;
    int bad = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int n_out : {E, 512, 129, 1}) {
        for (int T : {2, 3, 4, 6, 8, 9, 12, 13, 16}) {
            std::vector<uint16_t> w((size_t) n_out * N);
            std::vector<float> x((size_t) T * N);
            for (auto& v : w) v = bf16(nd(rng) * 0.05f);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw; float *dx, *dy1, *dyn;
            ck(cudaMalloc(&dw, w.size() * 2), "w"); ck(cudaMalloc(&dx, x.size() * 4), "x");
            ck(cudaMalloc(&dy1, (size_t) T * n_out * 4), "y1"); ck(cudaMalloc(&dyn, (size_t) T * n_out * 4), "yn");
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < T; ++t)
                basalt::kernels::bf16_gemv_fp32_mmvf(dx + (size_t) t * N, dw, dy1 + (size_t) t * n_out, N, n_out, nullptr);
            basalt::kernels::bf16_gemv_fp32_mmvf_cols(dx, dw, dyn, N, n_out, T, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> y1((size_t) T * n_out), yn((size_t) T * n_out);
            ck(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost), "down 1");
            ck(cudaMemcpy(yn.data(), dyn, yn.size() * 4, cudaMemcpyDeviceToHost), "down n");
            const bool same = std::memcmp(y1.data(), yn.data(), y1.size() * 4) == 0;
            std::printf("  mmvf cols  n_out %3d  T %d  %s\n", n_out, T, same ? "bit-identical" : "*** DIFFERS ***");
            if (!same) ++bad;
            if (n_out == E) {
                int *i1, *in_; float *w1, *wn;
                ck(cudaMalloc(&i1, (size_t) T * K * 4), "i1"); ck(cudaMalloc(&in_, (size_t) T * K * 4), "in");
                ck(cudaMalloc(&w1, (size_t) T * K * 4), "w1"); ck(cudaMalloc(&wn, (size_t) T * K * 4), "wn");
                for (int t = 0; t < T; ++t)
                    basalt::kernels::router_top10(dy1 + (size_t) t * E, 1, E, K, i1 + t * K, w1 + t * K, nullptr);
                basalt::kernels::router_top10(dy1, T, E, K, in_, wn, nullptr);
                ck(cudaDeviceSynchronize(), "sync top");
                std::vector<int> a((size_t) T * K), b((size_t) T * K);
                std::vector<float> fa((size_t) T * K), fb((size_t) T * K);
                ck(cudaMemcpy(a.data(), i1, a.size() * 4, cudaMemcpyDeviceToHost), "ids1");
                ck(cudaMemcpy(b.data(), in_, b.size() * 4, cudaMemcpyDeviceToHost), "idsn");
                ck(cudaMemcpy(fa.data(), w1, fa.size() * 4, cudaMemcpyDeviceToHost), "w1");
                ck(cudaMemcpy(fb.data(), wn, fb.size() * 4, cudaMemcpyDeviceToHost), "wn");
                const bool s2 = a == b && std::memcmp(fa.data(), fb.data(), fa.size() * 4) == 0;
                std::printf("  top10 n    T %d            %s\n", T, s2 ? "bit-identical" : "*** DIFFERS ***");
                if (!s2) ++bad;
                cudaFree(i1); cudaFree(in_); cudaFree(w1); cudaFree(wn);
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy1); cudaFree(dyn);
        }
    }
    // Qwen4-35B-A3B verify router (N=2048, E=256, K=8): fused_router_bf16_256_top8_multi width-invariance (T=1 vs T=2..8),
    // exact tie-breaking, parity against bf16_gemv_fp32_mmvf_multi + native_router_top10_multi, and cold-L2 timing.
    {
        const int N2 = 2048, E2 = 256, K2 = 8, MT = 8;
        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st), "stream");
        std::vector<uint16_t> hw((size_t) E2 * N2);
        std::vector<float> hx((size_t) MT * N2);
        for (auto& v : hw) v = bf16(nd(rng) * 0.05f);
        for (auto& v : hx) v = nd(rng);
        uint16_t* dw = nullptr;
        float *dx = nullptr, *dl1 = nullptr, *dln = nullptr, *dl_ref = nullptr;
        float *dw1 = nullptr, *dwn = nullptr, *dw_ref = nullptr;
        int32_t *di1 = nullptr, *din = nullptr, *di_ref = nullptr;
        ck(cudaMalloc(&dw, hw.size() * 2), "dw2");
        ck(cudaMalloc(&dx, hx.size() * 4), "dx2");
        ck(cudaMalloc(&dl1, (size_t) MT * E2 * 4), "dl1");
        ck(cudaMalloc(&dln, (size_t) MT * E2 * 4), "dln");
        ck(cudaMalloc(&dl_ref, (size_t) MT * E2 * 4), "dl_ref");
        ck(cudaMalloc(&dw1, (size_t) MT * K2 * 4), "dw1");
        ck(cudaMalloc(&dwn, (size_t) MT * K2 * 4), "dwn");
        ck(cudaMalloc(&dw_ref, (size_t) MT * K2 * 4), "dw_ref");
        ck(cudaMalloc(&di1, (size_t) MT * K2 * 4), "di1");
        ck(cudaMalloc(&din, (size_t) MT * K2 * 4), "din");
        ck(cudaMalloc(&di_ref, (size_t) MT * K2 * 4), "di_ref");
        ck(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "up dw2");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "up dx2");

        for (int t = 0; t < MT; ++t) {
            basalt::kernels::fused_router_bf16_256_top8_multi(
                dx + (size_t) t * N2, dw, dl1 + (size_t) t * E2, di1 + (size_t) t * K2, dw1 + (size_t) t * K2, 1, st);
        }
        ck(cudaStreamSynchronize(st), "sync t1");
        std::vector<float> hl1((size_t) MT * E2), hw_1((size_t) MT * K2);
        std::vector<int32_t> hi1((size_t) MT * K2);
        ck(cudaMemcpy(hl1.data(), dl1, hl1.size() * 4, cudaMemcpyDeviceToHost), "hl1");
        ck(cudaMemcpy(hw_1.data(), dw1, hw_1.size() * 4, cudaMemcpyDeviceToHost), "hw1");
        ck(cudaMemcpy(hi1.data(), di1, hi1.size() * 4, cudaMemcpyDeviceToHost), "hi1");

        for (int T = 1; T <= MT; ++T) {
            ck(cudaMemsetAsync(dln, 0xff, (size_t) T * E2 * 4, st), "clr l");
            basalt::kernels::fused_router_bf16_256_top8_multi(dx, dw, dln, din, dwn, T, st);
            basalt::kernels::bf16_gemv_fp32_mmvf_multi(dx, N2, dw, dl_ref, E2, N2, E2, T, st);
            basalt::kernels::native_router_top10_multi(dl_ref, di_ref, dw_ref, T, st, E2, K2);
            ck(cudaStreamSynchronize(st), "sync tn");
            std::vector<float> hln((size_t) T * E2), hwn((size_t) T * K2), hl_r((size_t) T * E2), hw_r((size_t) T * K2);
            std::vector<int32_t> hin((size_t) T * K2), hi_r((size_t) T * K2);
            ck(cudaMemcpy(hln.data(), dln, hln.size() * 4, cudaMemcpyDeviceToHost), "hln");
            ck(cudaMemcpy(hwn.data(), dwn, hwn.size() * 4, cudaMemcpyDeviceToHost), "hwn");
            ck(cudaMemcpy(hin.data(), din, hin.size() * 4, cudaMemcpyDeviceToHost), "hin");
            ck(cudaMemcpy(hl_r.data(), dl_ref, hl_r.size() * 4, cudaMemcpyDeviceToHost), "hlr");
            ck(cudaMemcpy(hw_r.data(), dw_ref, hw_r.size() * 4, cudaMemcpyDeviceToHost), "hwr");
            ck(cudaMemcpy(hi_r.data(), di_ref, hi_r.size() * 4, cudaMemcpyDeviceToHost), "hir");

            const bool width_eq = std::memcmp(hln.data(), hl1.data(), hln.size() * 4) == 0 &&
                                  std::memcmp(hwn.data(), hw_1.data(), hwn.size() * 4) == 0 &&
                                  std::memcmp(hin.data(), hi1.data(), hin.size() * 4) == 0;
            float max_l_diff = 0.0f, max_w_diff = 0.0f;
            int id_mismatch = 0;
            for (size_t i = 0; i < hln.size(); ++i) max_l_diff = std::max(max_l_diff, std::fabs(hln[i] - hl_r[i]));
            for (size_t i = 0; i < hin.size(); ++i) {
                id_mismatch += (hin[i] != hi_r[i]);
                max_w_diff = std::max(max_w_diff, std::fabs(hwn[i] - hw_r[i]));
            }
            const bool ok = width_eq && max_l_diff < 5e-5f && id_mismatch == 0 && max_w_diff < 5e-5f;
            std::printf("  fused_router 2048->256 top8  T %d  width %s  max|dl|=%.2e  ids=%s\n",
                        T, width_eq ? "bit-identical" : "DIFFERS", max_l_diff, id_mismatch ? "DIFFERS" : "exact");
            if (!ok) ++bad;
        }

        // Exact tie-breaking check (all-zero weights -> all logits 0 -> experts 0..7 with weight 0.125)
        ck(cudaMemsetAsync(dw, 0, hw.size() * 2, st), "zero dw");
        basalt::kernels::fused_router_bf16_256_top8_multi(dx, dw, dln, din, dwn, MT, st);
        ck(cudaStreamSynchronize(st), "sync tie");
        std::vector<int32_t> tie_i((size_t) MT * K2);
        std::vector<float> tie_w((size_t) MT * K2);
        ck(cudaMemcpy(tie_i.data(), din, tie_i.size() * 4, cudaMemcpyDeviceToHost), "tie_i");
        ck(cudaMemcpy(tie_w.data(), dwn, tie_w.size() * 4, cudaMemcpyDeviceToHost), "tie_w");
        bool tie_ok = true;
        for (int t = 0; t < MT; ++t) {
            for (int r = 0; r < K2; ++r) {
                if (tie_i[(size_t) t * K2 + r] != r || std::fabs(tie_w[(size_t) t * K2 + r] - 0.125f) > 1e-6f)
                    tie_ok = false;
            }
        }
        std::printf("  fused_router 256-way tie     T %d  %s\n", MT, tie_ok ? "exact (0..7)" : "*** FAIL ***");
        if (!tie_ok) ++bad;

        // Cold-L2 microbench: 40 distinct 1 MiB layer router matrices (40 MiB > 32 MiB sm_89 L2)
        const int NL = 40, ITERS = 20;
        uint16_t* dw_layers = nullptr;
        if (cudaMalloc(&dw_layers, (size_t) NL * E2 * N2 * 2) == cudaSuccess) {
            ck(cudaMemsetAsync(dw_layers, 0x3c, (size_t) NL * E2 * N2 * 2, st), "init 40L");
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            for (int T : {1, 2, 4, 8}) {
                for (int w = 0; w < 3; ++w)
                    for (int l = 0; l < NL; ++l)
                        basalt::kernels::fused_router_bf16_256_top8_multi(
                            dx, dw_layers + (size_t) l * E2 * N2, dln, din, dwn, T, st);
                cudaEventRecord(ev0, st);
                for (int it = 0; it < ITERS; ++it)
                    for (int l = 0; l < NL; ++l)
                        basalt::kernels::fused_router_bf16_256_top8_multi(
                            dx, dw_layers + (size_t) l * E2 * N2, dln, din, dwn, T, st);
                cudaEventRecord(ev1, st);
                cudaEventSynchronize(ev1);
                float ms_fused = 0.0f;
                cudaEventElapsedTime(&ms_fused, ev0, ev1);

                cudaEventRecord(ev0, st);
                for (int it = 0; it < ITERS; ++it)
                    for (int l = 0; l < NL; ++l) {
                        basalt::kernels::bf16_gemv_fp32_mmvf_multi(
                            dx, N2, dw_layers + (size_t) l * E2 * N2, dl_ref, E2, N2, E2, T, st);
                        basalt::kernels::native_router_top10_multi(dl_ref, di_ref, dw_ref, T, st, E2, K2);
                    }
                cudaEventRecord(ev1, st);
                cudaEventSynchronize(ev1);
                float ms_mmvf = 0.0f;
                cudaEventElapsedTime(&ms_mmvf, ev0, ev1);
                std::printf("  cold-40L bench T=%d: fused_router %.3f ms/40L (%.2f us/L) | mmvf+top8 %.3f ms/40L (%.2f us/L)\n",
                            T, ms_fused / ITERS, (ms_fused * 1000.0f) / (ITERS * NL),
                            ms_mmvf / ITERS, (ms_mmvf * 1000.0f) / (ITERS * NL));
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaFree(dw_layers);
        }

        for (void* p : {(void*) dw, (void*) dx, (void*) dl1, (void*) dln, (void*) dl_ref,
                        (void*) dw1, (void*) dwn, (void*) dw_ref, (void*) di1, (void*) din, (void*) di_ref})
            cudaFree(p);
        cudaStreamDestroy(st);
    }
    std::printf(bad ? "route_window_parity: %d FAILURES\n" : "route_window_parity OK\n", bad);
    return bad ? 1 : 0;
}
