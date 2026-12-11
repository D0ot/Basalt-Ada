// tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp - the verify window's PLE for every key form the packs use
// (BF16, native Q8_0, native Q2_0, native IQ4_XS) across both Qwen4-35B-A3B (2048/128) and Flash-Next (2560/160):
// ple_key_rows against the per-row projection inside ple_block and a CPU FP64 reference; then the window
// (ple_key_rows, multi-row value MMVF, native_ple_window, plain and segmented) against the per-row chain, bitwise,
// for windows of 1..16 rows.
//   ple_key_rows_parity [iters]
#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_postops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    ck(cudaDeviceSynchronize(), "up sync");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "down sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
float bf16f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
float half_f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
uint16_t f_half(float f) { return __half_as_ushort(__float2half(f)); }

int run_geometry(int n_embd, int head_dim, int iters) {
    k::ple_set_geometry(n_embd, head_dim);
    const int N = k::ple_n_embd(), H = k::NG_HC, D = k::ple_hc_dim(), HS = k::NG_HIST * D;
    constexpr int MT = 16;
    std::printf("=== ple_key_rows_parity: n_embd=%d head_dim=%d hc_dim=%d MT=%d ===\n", N, head_dim, D, MT);
    std::mt19937 rng(196u + (unsigned) N);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randv = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = off + sc * nd(rng); return v; };

    // Weights: BF16, Q8_0 (8), Q2_0 (42), IQ4_XS (23) keys ([D rows][N]), BF16 value ([N][N]), post-op weights
    std::vector<uint16_t> h_kb((size_t) D * N), h_vb((size_t) N * N);
    for (auto& x : h_kb) x = f2bf16(0.02f * nd(rng));
    for (auto& x : h_vb) x = f2bf16(0.02f * nd(rng));
    std::vector<uint8_t> h_k8((size_t) D * (N / 32) * 34), h_k2((size_t) D * (N / 64) * 18),
                         h_k4xs((size_t) D * (N / 256) * 136);
    for (size_t b = 0; b < h_k8.size() / 34; ++b) {
        const uint16_t d = f_half(0.0004f * (1.0f + 0.5f * std::fabs(nd(rng))));
        std::memcpy(&h_k8[b * 34], &d, 2);
        for (int i = 0; i < 32; ++i) h_k8[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    for (size_t b = 0; b < h_k2.size() / 18; ++b) {
        const uint16_t d = f_half(0.01f * (1.0f + 0.5f * std::fabs(nd(rng))));
        std::memcpy(&h_k2[b * 18], &d, 2);
        for (int i = 0; i < 16; ++i) h_k2[b * 18 + 2 + i] = (uint8_t) rng();
    }
    for (size_t b = 0; b < h_k4xs.size() / 136; ++b) {
        const uint16_t d = f_half(0.0002f * (1.0f + 0.5f * std::fabs(nd(rng))));
        std::memcpy(&h_k4xs[b * 136], &d, 2);
        for (int i = 2; i < 136; ++i) h_k4xs[b * 136 + (size_t) i] = (uint8_t) rng();
    }

    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = f_half(0.3f * nd(rng));
    const auto h_R = randv((size_t) MT * D, 1.0f, 0.0f), h_bo = randv((size_t) MT * N, 0.5f, 0.0f),
               h_inj = randv((size_t) MT * H, 2.0f, 0.0f), h_emb = randv((size_t) MT * N, 1.0f, 0.0f),
               h_hist = randv((size_t) MT * HS, 1.0f, 0.0f), h_nk = randv((size_t) D, 0.1f, 1.0f),
               h_nq = randv((size_t) D, 0.1f, 1.0f), h_nc = randv((size_t) D, 0.1f, 1.0f);
    uint16_t *kb = dalloc<uint16_t>(h_kb.size()), *vb = dalloc<uint16_t>(h_vb.size()), *cw = dalloc<uint16_t>(conv.size());
    uint8_t *k8 = dalloc<uint8_t>(h_k8.size()), *k2 = dalloc<uint8_t>(h_k2.size()), *k4xs = dalloc<uint8_t>(h_k4xs.size());
    float *R = dalloc<float>((size_t) MT * D), *bo = dalloc<float>((size_t) MT * N), *inj = dalloc<float>((size_t) MT * H),
          *emb = dalloc<float>((size_t) MT * N), *hist = dalloc<float>((size_t) MT * HS),
          *snap = dalloc<float>((size_t) MT * HS), *nk = dalloc<float>((size_t) D), *nq = dalloc<float>((size_t) D),
          *nc = dalloc<float>((size_t) D), *key = dalloc<float>((size_t) MT * D), *val = dalloc<float>((size_t) MT * N),
          *key1 = dalloc<float>((size_t) MT * D), *val1 = dalloc<float>((size_t) MT * N), *win = dalloc<float>(2 * (size_t) MT * D);
    void* q8 = dalloc<uint8_t>(k::native_q8_1_bytes(N, MT));
    void* q8one = dalloc<uint8_t>(k::native_q8_1_bytes(N));
    k::SegRow* dseg = dalloc<k::SegRow>(MT);
    up(kb, h_kb); up(vb, h_vb); up(cw, conv); up(k8, h_k8); up(k2, h_k2); up(k4xs, h_k4xs);
    up(bo, h_bo); up(inj, h_inj); up(emb, h_emb); up(nk, h_nk); up(nq, h_nq); up(nc, h_nc);
    void* scratch = nullptr;
    ck(cudaMalloc(&scratch, k::ple_block_scratch_bytes() + (size_t) D * 4 + 256), "scratch");
    float* normalized = (float*) ((uint8_t*) scratch + k::ple_block_scratch_bytes());
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    struct Form { const char* name; k::PleWeights w; };
    std::vector<Form> forms(4);
    for (auto& f : forms) {
        f.w.value_bf16 = vb; f.w.norm_key = nk; f.w.norm_query = nq; f.w.norm_conv = nc; f.w.conv1d_f16 = cw;
    }
    forms[0].name = "BF16";   forms[0].w.key_bf16 = kb;
    forms[1].name = "Q8_0";   forms[1].w.key_native_data = k8;   forms[1].w.key_native_type = 8;  forms[1].w.key_native_q8_1 = q8one;
    forms[2].name = "Q2_0";   forms[2].w.key_native_data = k2;   forms[2].w.key_native_type = 42; forms[2].w.key_native_q8_1 = q8one;
    forms[3].name = "IQ4_XS"; forms[3].w.key_native_data = k4xs; forms[3].w.key_native_type = 23; forms[3].w.key_native_q8_1 = q8one;

    // CPU FP64 reference across ALL 4 key forms (BF16, Q8_0, Q2_0, IQ4_XS)
    auto cpu_key = [&](int form, const float* x, std::vector<double>& y) {
        y.assign((size_t) D, 0.0);
        std::vector<double> x_deq((size_t) N);
        for (int b = 0; b < N / 32; ++b) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
            const float d = amax / 127.0f;
            const double dx = (double) half_f(f_half(d));
            for (int i = 0; i < 32; ++i) {
                const int q = amax == 0.0f ? 0 : (int) std::roundf(x[b * 32 + i] / d);
                x_deq[(size_t) (b * 32 + i)] = dx * (double) q;
            }
        }
        std::vector<float> w_row((size_t) N);
        for (int o = 0; o < D; ++o) {
            double s = 0.0;
            if (form == 0) {
                for (int i = 0; i < N; ++i) s += (double) bf16f(h_kb[(size_t) o * N + i]) * (double) x[i];
            } else {
                if (form == 1) {
                    for (int b = 0; b < N / 32; ++b)
                        basalt::dequantize_q8_0(&h_k8[((size_t) o * (N / 32) + b) * 34], w_row.data() + b * 32);
                } else if (form == 2) {
                    for (int b = 0; b < N / 64; ++b)
                        basalt::dequantize_q2_0(&h_k2[((size_t) o * (N / 64) + b) * 18], w_row.data() + b * 64);
                } else {
                    for (int b = 0; b < N / 256; ++b)
                        basalt::dequantize_iq4_xs(&h_k4xs[((size_t) o * (N / 256) + b) * 136], w_row.data() + b * 256);
                }
                for (int i = 0; i < N; ++i) s += (double) w_row[(size_t) i] * x_deq[(size_t) i];
            }
            y[(size_t) o] = s;
        }
    };

    int fail = 0;
    for (int f = 0; f < (int) forms.size(); ++f) {
        const k::PleWeights& w = forms[(size_t) f].w;
        for (int t = 0; t < MT; ++t) {
            if (f == 0) {
                k::bf16_gemv_fp32_mmvf(emb + (size_t) t * N, kb, key1 + (size_t) t * D, N, D, st);
            } else {
                k::native_quantize_q8_1(emb + (size_t) t * N, q8one, N, 1, st);
                k::native_mmvq(w.key_native_type, w.key_native_data, q8one, key1 + (size_t) t * D, N, D, 1, st);
            }
            k::bf16_gemv_fp32_mmvf(emb + (size_t) t * N, vb, val1 + (size_t) t * N, N, N, st);
        }
        const auto rk = down(key1, (size_t) MT * D), rv = down(val1, (size_t) MT * N);
        for (int T = 1; T <= MT; ++T) {
            ck(cudaMemsetAsync(key, 0xa5, (size_t) MT * D * 4, st), "poison");
            k::ple_key_rows(emb, T, w, key, q8, st);
            k::bf16_gemv_fp32_mmvf_multi(emb, N, vb, val, N, N, N, T, st);
            const auto gk = down(key, (size_t) T * D), gv = down(val, (size_t) T * N);
            const size_t dk = ndiff(gk, std::vector<float>(rk.begin(), rk.begin() + (long) gk.size())),
                         dv = ndiff(gv, std::vector<float>(rv.begin(), rv.begin() + (long) gv.size()));
            if (dk + dv != 0 || T == 1 || T == 8 || T == MT)
                std::printf("%-6s projections T=%2d  key %zu  value %zu  differing values%s\n", forms[(size_t) f].name,
                            T, dk, dv, dk + dv ? "  DIFF" : "");
            fail += dk + dv != 0;
        }
        {
            double worst = 0;
            for (int t : {0, 7, 8, 15}) {
                std::vector<double> ref;
                cpu_key(f, &h_emb[(size_t) t * N], ref);
                double amax = 0;
                for (double v : ref) amax = std::fmax(amax, std::fabs(v));
                for (int o = 0; o < D; ++o) worst = std::fmax(worst, std::fabs(ref[(size_t) o] - rk[(size_t) t * D + o]) / amax);
            }
            // Q2_0 uses Q8_1's FP16 sum field s in native_mmvq (~5e-4), others < 1e-4
            const double tol = (f == 2) ? 2e-3 : 2e-4;
            const bool ok = worst < tol;
            std::printf("%-6s key vs CPU FP64 reference: max error %.3e of the row's largest%s\n", forms[(size_t) f].name,
                        worst, ok ? "" : "  FAIL");
            fail += !ok;
        }

        auto chain = [&](int r0, int n, float* h, float* sn) {
            for (int t = r0; t < r0 + n; ++t) {
                float* Rt = R + (size_t) t * D;
                k::native_gr_post(Rt, bo + (size_t) t * N, inj + (size_t) t * H, Rt, N, H, st);
                k::PleOut po;
                po.normalized = normalized;
                po.result = Rt;
                k::ple_block(emb + (size_t) t * N, Rt, h, w, po, scratch, st);
                k::ple_history_advance(h, normalized, st);
                ck(cudaMemcpyAsync(sn + (size_t) t * HS, h, (size_t) HS * 4, cudaMemcpyDeviceToDevice, st), "snap");
            }
        };
        auto window = [&](int T, const k::SegRow* segs) {
            k::ple_key_rows(emb, T, w, key, q8, st);
            k::bf16_gemv_fp32_mmvf_multi(emb, N, vb, val, N, N, N, T, st);
            k::PleWindowArgs a;
            a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hist; a.hist_snap = snap;
            a.scratch = win; a.T = T; a.segs = segs;
            k::native_ple_window(a, w, st);
        };
        auto reset = [&] {
            ck(cudaDeviceSynchronize(), "sync");
            up(R, h_R); up(hist, h_hist);
            ck(cudaMemset(snap, 0, (size_t) MT * HS * 4), "memset");
            ck(cudaDeviceSynchronize(), "sync");
        };
        for (int T = 1; T <= MT; ++T) {
            for (int trial = 0; trial < 4; ++trial) {
                std::vector<int> lens;
                if (trial == 0) lens = {T};
                else if (trial == 1) lens.assign((size_t) T, 1);
                else if (trial == 2 && T >= 2) lens = {T / 2, T - T / 2};
                else {
                    for (int left = T; left > 0;) {
                        const int n = 1 + (int) (rng() % (unsigned) left);
                        lens.push_back(n);
                        left -= n;
                    }
                }
                std::vector<k::SegRow> tab((size_t) T);
                for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                    for (int j = 0; j < lens[s2]; ++j) {
                        k::SegRow& e = tab[r0 + (size_t) j];
                        std::memset(&e, 0, sizeof e);
                        e.row0 = (int32_t) r0; e.j = j; e.n = lens[s2]; e.n_keep = lens[s2];
                    }
                up(dseg, tab);
                std::vector<float> out[2][3];
                for (int v = 0; v < 2; ++v) {
                    reset();
                    if (v == 0) {
                        for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                            chain((int) r0, lens[s2], hist + (trial == 0 ? 0 : r0 * HS), snap);
                    } else {
                        window(T, trial == 0 ? nullptr : dseg);
                    }
                    out[v][0] = down(R, (size_t) T * D);
                    std::vector<float> hh = down(hist, (size_t) T * HS), keep;
                    for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                        keep.insert(keep.end(), hh.begin() + (long) (r0 * HS), hh.begin() + (long) ((r0 + 1) * HS));
                    out[v][1] = keep;
                    out[v][2] = down(snap, (size_t) T * HS);
                }
                const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]),
                             d2 = ndiff(out[0][2], out[1][2]);
                if (d0 + d1 + d2 != 0 || ((T == 1 || T == 8 || T == MT) && trial < 3)) {
                    std::printf("%-6s window T=%2d [", forms[(size_t) f].name, T);
                    for (int n : lens) std::printf(" %d", n);
                    std::printf(" ]  result %zu  history %zu  snapshots %zu  differing values%s\n", d0, d1, d2,
                                d0 + d1 + d2 ? "  DIFF" : "");
                }
                fail += d0 + d1 + d2 != 0;
            }
        }
        for (int T : {1, 8, 16}) {
            float ms[2];
            for (int v = 0; v < 2; ++v) {
                reset();
                cudaGraph_t g;
                cudaGraphExec_t ge;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
                if (v == 0) chain(0, T, hist, snap); else window(T, nullptr);
                ck(cudaStreamEndCapture(st, &g), "end capture");
                ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
                for (int i = 0; i < 10; ++i) cudaGraphLaunch(ge, st);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0, st);
                for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, st);
                cudaEventRecord(e1, st);
                ck(cudaEventSynchronize(e1), "bench");
                cudaEventElapsedTime(&ms[v], e0, e1);
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            std::printf("bench: %-6s key T=%2d  per-row chain %.2f us  window %.2f us\n", forms[(size_t) f].name, T,
                        1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
        }
    }

    cudaStreamDestroy(st);
    cudaFree(scratch);
    for (void* p : {(void*) kb, (void*) vb, (void*) cw, (void*) k8, (void*) k2, (void*) k4xs,
                    (void*) R, (void*) bo, (void*) inj, (void*) emb, (void*) hist, (void*) snap,
                    (void*) nk, (void*) nq, (void*) nc, (void*) key, (void*) val, (void*) key1,
                    (void*) val1, (void*) win, q8, q8one, (void*) dseg})
        cudaFree(p);
    return fail;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    int fail = 0;
    fail += run_geometry(2048, 128, iters);   // Qwen4-35B-A3B
    fail += run_geometry(2560, 160, iters);   // Flash-Next
    std::printf("%s\n", fail ? "PLE KEY ROWS PARITY FAILED" : "PLE KEY ROWS PARITY OK (bitwise, 2048 & 2560, T=1..16)");
    return fail ? 1 : 0;
}
