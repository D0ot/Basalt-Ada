// tests/models/qwen4exp/kernels/ple_win_parity.cpp - native_ple_window against the verify window's per-row chain (native_gr_post,
// ple_block_projected, ple_history_advance, the history copy), bitwise, for windows of 1..16 rows (plain & segmented)
// across both Qwen4-35B-A3B (2048/128) and Flash-Next (2560/160) geometries.
//   ple_win_parity [iters]
#include "basalt/models/qwen4exp/kernels/native_gr_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}

int run_geometry(int n_embd, int head_dim, int iters) {
    k::ple_set_geometry(n_embd, head_dim);
    const int N = k::ple_n_embd(), H = k::NG_HC, D = k::ple_hc_dim(), HS = k::NG_HIST * D;
    constexpr int MT = 16;
    std::printf("=== ple_win_parity: n_embd=%d head_dim=%d hc_dim=%d MT=%d ===\n", N, head_dim, D, MT);
    std::mt19937 rng(23u + (unsigned) N);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randv = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = off + sc * nd(rng); return v; };
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = __half_as_ushort(__float2half(0.3f * nd(rng)));
    const auto h_R = randv((size_t) MT * D, 1.0f, 0.0f), h_bo = randv((size_t) MT * N, 0.5f, 0.0f),
               h_inj = randv((size_t) MT * H, 2.0f, 0.0f), h_key = randv((size_t) MT * D, 0.2f, 0.0f),
               h_val = randv((size_t) MT * N, 0.5f, 0.0f), h_hist = randv((size_t) HS, 1.0f, 0.0f),
               h_nk = randv((size_t) D, 0.1f, 1.0f), h_nq = randv((size_t) D, 0.1f, 1.0f), h_nc = randv((size_t) D, 0.1f, 1.0f);
    float *R = dalloc<float>((size_t) MT * D), *bo = dalloc<float>((size_t) MT * N), *inj = dalloc<float>((size_t) MT * H),
          *key = dalloc<float>((size_t) MT * D), *val = dalloc<float>((size_t) MT * N), *hist = dalloc<float>((size_t) HS),
          *snap = dalloc<float>((size_t) MT * HS), *nk = dalloc<float>((size_t) D), *nq = dalloc<float>((size_t) D),
          *nc = dalloc<float>((size_t) D), *win = dalloc<float>(2 * (size_t) MT * D);
    uint16_t* cw = dalloc<uint16_t>(4 * (size_t) D);
    up(bo, h_bo); up(inj, h_inj); up(key, h_key); up(val, h_val); up(nk, h_nk); up(nq, h_nq); up(nc, h_nc); up(cw, conv);
    void* scratch = nullptr;
    ck(cudaMalloc(&scratch, k::ple_block_scratch_bytes() + (size_t) D * 4 + 256), "scratch");
    float* normalized = (float*) ((uint8_t*) scratch + k::ple_block_scratch_bytes());
    k::PleWeights w;
    w.norm_key = nk; w.norm_query = nq; w.norm_conv = nc; w.conv1d_f16 = cw;
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    auto reference = [&](int T) {
        for (int t = 0; t < T; ++t) {
            float* Rt = R + (size_t) t * D;
            k::native_gr_post(Rt, bo + (size_t) t * N, inj + (size_t) t * H, Rt, N, H, st);
            k::PleOut po;
            po.normalized = normalized;
            po.result = Rt;
            k::ple_block_projected(key + (size_t) t * D, val + (size_t) t * N, Rt, hist, w, po, scratch, st);
            k::ple_history_advance(hist, normalized, st);
            ck(cudaMemcpyAsync(snap + (size_t) t * HS, hist, (size_t) HS * 4, cudaMemcpyDeviceToDevice, st), "snap");
        }
    };
    auto fused = [&](int T) {
        k::PleWindowArgs a;
        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hist; a.hist_snap = snap;
        a.scratch = win; a.T = T;
        k::native_ple_window(a, w, st);
    };
    auto reset = [&] {
        ck(cudaDeviceSynchronize(), "sync");
        up(R, h_R); up(hist, h_hist);
        ck(cudaMemsetAsync(snap, 0, (size_t) MT * HS * 4, st), "memset");
        ck(cudaStreamSynchronize(st), "sync");
    };
    int fail = 0;
    for (int T = 1; T <= MT; ++T) {
        std::vector<float> out[2][3];
        for (int v = 0; v < 2; ++v) {
            reset();
            if (v == 0) reference(T); else fused(T);
            ck(cudaStreamSynchronize(st), "sync");
            out[v][0] = down(R, (size_t) T * D);
            out[v][1] = down(hist, (size_t) HS);
            out[v][2] = down(snap, (size_t) T * HS);
        }
        const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
        std::printf("T=%2d  result %zu  history %zu  snapshots %zu  differing values%s\n", T, d0, d1, d2,
                    d0 + d1 + d2 ? "  DIFF" : "");
        fail += d0 + d1 + d2 != 0;
    }

    // Segmented batch windows across T = 1..16 (including 1x16, 2x8, 7+9, and random splits)
    {
        const auto h_hists = randv((size_t) MT * HS, 1.0f, 0.0f);
        float* hists = dalloc<float>((size_t) MT * HS);
        float* hsnap = dalloc<float>((size_t) MT * HS);
        k::SegRow* dseg = dalloc<k::SegRow>(MT);
        for (int T = 1; T <= MT; ++T) {
            for (int trial = 0; trial < 6; ++trial) {
                std::vector<int> lens;
                if (trial == 0) {
                    lens.assign((size_t) T, 1);
                } else if (trial == 1 && T >= 2) {
                    lens = {T / 2, T - T / 2};
                } else {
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
                std::vector<float> out[2][3];
                for (int v = 0; v < 2; ++v) {
                    ck(cudaDeviceSynchronize(), "sync");
                    up(R, h_R); up(hists, h_hists); up(dseg, tab);
                    ck(cudaMemsetAsync(hsnap, 0, (size_t) MT * HS * 4, st), "memset");
                    ck(cudaStreamSynchronize(st), "sync");
                    if (v == 0) {
                        for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2) {
                            k::PleWindowArgs a;
                            a.R = R + r0 * D; a.block_out = bo + r0 * N; a.inject = inj + r0 * H;
                            a.key = key + r0 * D; a.value = val + r0 * N; a.history = hists + r0 * HS;
                            a.hist_snap = hsnap + r0 * HS; a.scratch = win; a.T = lens[s2];
                            k::native_ple_window(a, w, st);
                        }
                    } else {
                        k::PleWindowArgs a;
                        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hists;
                        a.hist_snap = hsnap; a.scratch = win; a.T = T; a.segs = dseg;
                        k::native_ple_window(a, w, st);
                    }
                    ck(cudaStreamSynchronize(st), "sync");
                    out[v][0] = down(R, (size_t) T * D);
                    std::vector<float> hh = down(hists, (size_t) T * HS), sn = down(hsnap, (size_t) T * HS), keep;
                    for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                        keep.insert(keep.end(), hh.begin() + (long) (r0 * HS), hh.begin() + (long) ((r0 + 1) * HS));
                    out[v][1] = keep;
                    out[v][2] = sn;
                }
                const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
                if (d0 + d1 + d2 != 0 || ((T == 8 || T == 16) && trial < 2)) {
                    std::printf("segments T=%2d [", T);
                    for (int n : lens) std::printf(" %d", n);
                    std::printf(" ]  result %zu  history %zu  snapshots %zu  differing values%s\n", d0, d1, d2,
                                d0 + d1 + d2 ? "  DIFF" : "");
                }
                fail += d0 + d1 + d2 != 0;
            }
        }
        cudaFree(hists); cudaFree(hsnap); cudaFree(dseg);
    }

    // microbench: each form captured once per T, replayed
    for (int T : {1, 4, 8, 16}) {
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            reset();
            cudaGraph_t g;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            if (v == 0) reference(T); else fused(T);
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
        std::printf("bench: T=%2d  per-row chain %.2f us  window %.2f us\n", T, 1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
    }

    cudaStreamDestroy(st);
    cudaFree(scratch);
    for (void* p : {(void*) R, (void*) bo, (void*) inj, (void*) key, (void*) val, (void*) hist,
                    (void*) snap, (void*) nk, (void*) nq, (void*) nc, (void*) win, (void*) cw})
        cudaFree(p);
    return fail;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    int fail = 0;
    fail += run_geometry(2048, 128, iters);   // Qwen4-35B-A3B
    fail += run_geometry(2560, 160, iters);   // Flash-Next
    std::printf("%s\n", fail ? "PLE WINDOW PARITY FAILED" : "PLE WINDOW PARITY OK (bitwise, 2048 & 2560, T=1..16)");
    return fail ? 1 : 0;
}
