// tests/models/qwen4exp/kernels/q80_vhead_parity.cpp - the Q8_0 head in bit planes (q80p) and its two-stage verify head.
//   1. The planes: a head packed and unpacked again holds the same bytes.
//   2. q80p_mmvq and q80p_mmvq_rows_multi on the planes against native_mmvq on the Q8_0 rows: bitwise at 1..16 columns,
//      each column the bits of its one-column call; against a CPU reference (double) on sampled rows.
//   3. q80p_vhead at K = 1, 20, 64, 0 across 1..16 columns: per column the K largest entries are the exact head's ids
//      in the same order with the same bits, every other entry is at or above its exact logit and below the K-th, the
//      sampler draws the same tokens and probabilities, and a column's entries do not depend on the window's width.
//   4. Multi-card split head across 1..8 columns (q80p_vhead_post / fetch / list / merge).
//   5. Cold microbench at the head's shape across both 2048 (Qwen4-35B-A3B) and 2560 (Flash-Next) widths.
//   q80_vhead_parity [rows] [iters]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
constexpr int kBlk = 34, kMaxT = 16, kSplitMaxT = 8;

void quantize_row(const float* w, int bpr, uint8_t* out) {
    for (int b = 0; b < bpr; ++b) {
        float amax = 0.0f;
        for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[b * 32 + l]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const __half dh = __float2half(d);
        std::memcpy(out + (size_t) b * kBlk, &dh, 2);
        for (int l = 0; l < 32; ++l) out[(size_t) b * kBlk + 2 + l] = (uint8_t) (int8_t) std::lround(w[b * 32 + l] * id);
    }
}
double dot_ref(const uint8_t* row, const uint8_t* xq, int bpr) {
    double s = 0.0;
    for (int b = 0; b < bpr; ++b) {
        __half dw, dx;
        std::memcpy(&dw, row + (size_t) b * kBlk, 2);
        std::memcpy(&dx, xq + (size_t) b * 36, 2);
        long long si = 0;
        for (int l = 0; l < 32; ++l) si += (long long) (int8_t) row[(size_t) b * kBlk + 2 + l] * (int8_t) xq[(size_t) b * 36 + 4 + l];
        s += (double) __half2float(dw) * (double) __half2float(dx) * (double) si;
    }
    return s;
}
std::vector<int> top_ids(const float* y, int rows, int n) {
    std::vector<int> id((size_t) rows);
    std::iota(id.begin(), id.end(), 0);
    std::partial_sort(id.begin(), id.begin() + n, id.end(), [&](int a, int b) { return y[a] > y[b] || (y[a] == y[b] && a < b); });
    id.resize((size_t) n);
    return id;
}
bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }
}  // namespace

static int run_width(int kNin, int rows, int iters) {
    const int kBpr = kNin / 32;
    const size_t kRb = (size_t) kBpr * kBlk;
    std::printf("=== q80_vhead_parity n_in=%d (kb=%d) rows=%d ncols=1..%d ===\n", kNin, kBpr, rows, kMaxT);
    int fail = 0;
    std::mt19937_64 rng(35);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float sw = 0.02f;
    std::vector<uint8_t> hw((size_t) rows * kRb);
    std::vector<float> xs((size_t) kMaxT * kNin);
    for (float& v : xs) v = nd(rng);
    std::vector<int> planted;
    {
        std::vector<float> wr(kNin);
        std::vector<int> pick((size_t) rows, -1);
        std::uniform_int_distribution<int> ur(0, rows - 1);
        for (int c = 0; c < kMaxT; ++c)
            for (int i = 0; i < 64 && i < rows / (2 * kMaxT); ++i) {
                int r;
                do r = ur(rng); while (pick[(size_t) r] >= 0);
                pick[(size_t) r] = c * 64 + i;
                planted.push_back(r);
            }
        std::vector<double> xn(kMaxT, 0.0);
        for (int c = 0; c < kMaxT; ++c) {
            for (int l = 0; l < kNin; ++l) xn[c] += (double) xs[(size_t) c * kNin + l] * xs[(size_t) c * kNin + l];
            xn[c] = std::sqrt(xn[c]);
        }
        for (int r = 0; r < rows; ++r) {
            for (int l = 0; l < kNin; ++l) wr[l] = sw * nd(rng);
            if (pick[(size_t) r] >= 0) {
                const int c = pick[(size_t) r] / 64, i = pick[(size_t) r] % 64;
                const double beta = (20.0 - 0.25 * i) * sw / xn[c];
                for (int l = 0; l < kNin; ++l) wr[l] += (float) (beta * xs[(size_t) c * kNin + l]);
            }
            quantize_row(wr.data(), kBpr, &hw[(size_t) r * kRb]);
        }
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    void *w8 = nullptr, *wp = nullptr, *xq = nullptr, *scratch = nullptr;
    float *xf = nullptr, *y0 = nullptr, *y1 = nullptr;
    int* kd = nullptr;
    const size_t xb = k::native_q8_1_bytes(kNin, kMaxT);
    ck(cudaMalloc(&w8, hw.size()), "w8");
    ck(cudaMalloc(&wp, hw.size()), "wp");
    ck(cudaMalloc(&xq, xb), "xq");
    ck(cudaMalloc((void**) &xf, xs.size() * 4), "xf");
    ck(cudaMalloc((void**) &y0, (size_t) kMaxT * rows * 4), "y0");
    ck(cudaMalloc((void**) &y1, (size_t) kMaxT * rows * 4), "y1");
    ck(cudaMalloc((void**) &kd, sizeof(int)), "k");
    ck(cudaMalloc(&scratch, k::q80p_vhead_scratch_bytes()), "scratch");
    ck(cudaMemset(scratch, 0, k::q80p_vhead_scratch_bytes()), "scratch zero");
    ck(cudaMemcpy(w8, hw.data(), hw.size(), cudaMemcpyHostToDevice), "w8 up");
    ck(cudaMemcpy(wp, hw.data(), hw.size(), cudaMemcpyHostToDevice), "wp up");
    ck(cudaMemcpy(xf, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice), "x up");
    k::native_quantize_q8_1(xf, xq, kNin, kMaxT, s);
    std::vector<uint8_t> hxq(xb);
    ck(cudaMemcpyAsync(hxq.data(), xq, xb, cudaMemcpyDeviceToHost, s), "xq down");

    // ---- 1. the planes round trip
    k::q80p_pack(wp, rows, s, kNin);
    {
        void* rt = nullptr;
        ck(cudaMalloc(&rt, hw.size()), "rt");
        ck(cudaMemcpyAsync(rt, wp, hw.size(), cudaMemcpyDeviceToDevice, s), "rt copy");
        k::q80p_unpack(rt, rows, s, kNin);
        std::vector<uint8_t> back(hw.size());
        ck(cudaMemcpyAsync(back.data(), rt, back.size(), cudaMemcpyDeviceToHost, s), "rt down");
        ck(cudaStreamSynchronize(s), "rt sync");
        const bool ok = back == hw;
        std::printf("planes: pack + unpack %s\n", ok ? "bitwise the Q8_0 rows" : "DIFFERS");
        if (!ok) fail = 1;
        cudaFree(rt);
    }

    // ---- 2. the exact pass across 1..16 columns
    std::vector<float> one((size_t) kMaxT * rows);
    for (int c = 0; c < kMaxT; ++c) {
        k::native_mmvq(8, w8, (const uint8_t*) xq + (size_t) c * kBpr * 36, y0, kNin, rows, 1, s);
        ck(cudaMemcpyAsync(&one[(size_t) c * rows], y0, (size_t) rows * 4, cudaMemcpyDeviceToHost, s), "one");
    }
    ck(cudaStreamSynchronize(s), "one sync");
    {
        double max_abs = 0.0, max_scaled = 0.0;
        size_t nonfinite = 0;
        std::vector<int> sample(planted);
        for (int r = 0; r < rows; r += 97) sample.push_back(r);
        for (int c = 0; c < kMaxT; ++c)
            for (int r : sample) {
                const double ref = dot_ref(&hw[(size_t) r * kRb], &hxq[(size_t) c * kBpr * 36], kBpr);
                const double got = (double) one[(size_t) c * rows + r];
                if (!std::isfinite(got) || !std::isfinite(ref)) { ++nonfinite; continue; }
                const double e = std::fabs(got - ref);
                max_abs = std::max(max_abs, e);
                // Zero-mean Gaussian rows sum 64..80 O(0.1) block products and can cancel near 0 while carrying ~2e-6
                // FP32 summation noise; scale by max(1, |ref|) so near-zero rows check atol and planted rows check rtol.
                max_scaled = std::max(max_scaled, e / std::max(1.0, std::fabs(ref)));
            }
        std::printf("native_mmvq vs CPU reference (%zu rows x %d columns): max abs %.3e, max err/max(1,|ref|) %.3e (nonfinite %zu)\n",
                    sample.size(), kMaxT, max_abs, max_scaled, nonfinite);
        if (nonfinite || !std::isfinite(max_scaled) || max_scaled > 1e-4) fail = 1;
    }
    for (int nc = 1; nc <= kMaxT; ++nc) {
        k::native_mmvq(8, w8, xq, y0, kNin, rows, nc, s);
        k::q80p_mmvq(wp, xq, y1, kNin, rows, nc, s);
        std::vector<float> a((size_t) nc * rows), b(a.size());
        ck(cudaMemcpyAsync(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost, s), "a");
        ck(cudaMemcpyAsync(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost, s), "b");
        ck(cudaStreamSynchronize(s), "exact sync");
        const bool vs_native = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        const bool vs_one = std::memcmp(b.data(), one.data(), b.size() * 4) == 0;
        if (!vs_native || !vs_one || nc == 1 || nc == 8 || nc == 9 || nc == 15 || nc == 16)
            std::printf("q80p_mmvq ncols %2d: vs native_mmvq %s, vs one column each %s\n", nc,
                        vs_native ? "bitwise" : "DIFFERS", vs_one ? "bitwise" : "DIFFERS");
        if (!vs_native || !vs_one) fail = 1;
    }
    const int split_rows = (int) ((int64_t) rows * 201984 / 248320) / 256 * 256;
    for (const int r0 : {rows - rows / 5, split_rows}) {
        const int r1 = rows - r0;
        void* wq = nullptr;
        ck(cudaMalloc(&wq, (size_t) r1 * kRb), "range copy");
        ck(cudaMemcpyAsync(wq, (const uint8_t*) wp + (size_t) r0 * kRb, (size_t) r1 * kRb, cudaMemcpyDeviceToDevice, s),
           "range copy up");
        for (int nc : {1, 8, 9, 16}) {
            k::q80p_mmvq(wp, xq, y1, kNin, r0, nc, s);
            k::q80p_mmvq(wq, xq, y0, kNin, r1, nc, s);
            std::vector<float> a((size_t) nc * r0), b((size_t) nc * r1);
            ck(cudaMemcpyAsync(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost, s), "range a");
            ck(cudaMemcpyAsync(b.data(), y0, b.size() * 4, cudaMemcpyDeviceToHost, s), "range b");
            ck(cudaStreamSynchronize(s), "range sync");
            bool ok = true;
            for (int c = 0; c < nc; ++c)
                ok = ok && std::memcmp(&a[(size_t) c * r0], &one[(size_t) c * rows], (size_t) r0 * 4) == 0 &&
                     std::memcmp(&b[(size_t) c * r1], &one[(size_t) c * rows + r0], (size_t) r1 * 4) == 0;
            std::printf("q80p_mmvq rows %d + %d ncols %2d: %s\n", r0, r1, nc, ok ? "bitwise the whole head's" : "DIFFERS");
            if (!ok) fail = 1;
        }
        cudaFree(wq);
    }

    // ---- 2b. multi-column mapped rows across ncols = 1..16 (DFlash2 Listed mode on q80p bit planes, with -1 sentinels)
    {
        const int nsub = std::min(rows, 4096);
        std::vector<int32_t> hmap((size_t) nsub);
        for (int i = 0; i < nsub; ++i) hmap[(size_t) i] = (i % 13 == 5) ? -1 : ((i * 37 + 11) % rows);
        int32_t* dmap = nullptr;
        float* ysub = nullptr;
        ck(cudaMalloc(&dmap, (size_t) nsub * sizeof(int32_t)), "dmap");
        ck(cudaMalloc(&ysub, (size_t) kMaxT * nsub * sizeof(float)), "ysub");
        ck(cudaMemcpyAsync(dmap, hmap.data(), (size_t) nsub * sizeof(int32_t), cudaMemcpyHostToDevice, s), "dmap up");
        std::vector<float> hsub((size_t) kMaxT * nsub);
        bool all_ok = true;
        for (int nc = 1; nc <= kMaxT; ++nc) {
            ck(cudaMemsetAsync(ysub, 0xa5, (size_t) kMaxT * nsub * sizeof(float), s), "ysub poison");
            if (!k::q80p_mmvq_rows_multi(wp, dmap, xq, ysub, kNin, nsub, nc, s)) { all_ok = false; break; }
            ck(cudaMemcpyAsync(hsub.data(), ysub, (size_t) nc * nsub * sizeof(float), cudaMemcpyDeviceToHost, s), "ysub down");
            ck(cudaStreamSynchronize(s), "ysub sync");
            for (int c = 0; c < nc; ++c) {
                for (int i = 0; i < nsub; ++i) {
                    const float got = hsub[(size_t) c * nsub + i];
                    const int wid = hmap[(size_t) i];
                    const bool ok = (wid < 0) ? (std::isinf(got) && got < 0.0f)
                                              : same_bits(got, one[(size_t) c * rows + wid]);
                    if (!ok) { all_ok = false; break; }
                }
            }
        }
        // Also verify default stream (nullptr) acceptance and bitwise parity on 16 columns.
        if (all_ok) {
            ck(cudaStreamSynchronize(s), "pre-null sync");
            ck(cudaMemset(ysub, 0xa5, (size_t) kMaxT * nsub * sizeof(float)), "ysub null poison");
            if (!k::q80p_mmvq_rows_multi(wp, dmap, xq, ysub, kNin, nsub, kMaxT, nullptr)) {
                all_ok = false;
            } else {
                ck(cudaMemcpy(hsub.data(), ysub, (size_t) kMaxT * nsub * sizeof(float), cudaMemcpyDeviceToHost), "ysub null down");
                for (int c = 0; c < kMaxT && all_ok; ++c) {
                    for (int i = 0; i < nsub; ++i) {
                        const float got = hsub[(size_t) c * nsub + i];
                        const int wid = hmap[(size_t) i];
                        const bool ok = (wid < 0) ? (std::isinf(got) && got < 0.0f)
                                                  : same_bits(got, one[(size_t) c * rows + wid]);
                        if (!ok) { all_ok = false; break; }
                    }
                }
            }
        }
        std::printf("q80p_mmvq_rows_multi nsub %d ncols 1..%d (+nullptr stream): %s\n", nsub, kMaxT, all_ok ? "bitwise + -inf OK" : "DIFFERS");
        if (!all_ok) fail = 1;
        cudaFree(dmap);
        cudaFree(ysub);
    }

    // ---- 3. the two-stage single-card head across ncols = 1..16
    const int keeps[3] = {1, 20, 64};
    std::vector<double> rescored(4 * (kMaxT + 1), 0.0);
    for (int ki = 0; ki < 4; ++ki) {
        const int K = ki < 3 ? keeps[ki] : 0;
        ck(cudaMemcpyAsync(kd, &K, sizeof(int), cudaMemcpyHostToDevice, s), "k up");
        std::vector<float> first((size_t) kMaxT * rows);
        for (int c = 0; c < kMaxT; ++c) {
            k::q80p_vhead(wp, (const uint8_t*) xq + (size_t) c * kBpr * 36, y1, kNin, rows, 1, kd, scratch, s);
            ck(cudaMemcpyAsync(&first[(size_t) c * rows], y1, (size_t) rows * 4, cudaMemcpyDeviceToHost, s), "first");
        }
        ck(cudaStreamSynchronize(s), "first sync");
        for (int nc = 1; nc <= kMaxT; ++nc) {
            k::q80p_vhead(wp, xq, y1, kNin, rows, nc, kd, scratch, s);
            std::vector<float> b((size_t) nc * rows);
            ck(cudaMemcpyAsync(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost, s), "vhead");
            ck(cudaStreamSynchronize(s), "vhead sync");
            long top_bad = 0, below = 0, above_kth = 0, n_exact = 0;
            const bool width_bad = std::memcmp(b.data(), first.data(), b.size() * 4) != 0;
            for (int c = 0; c < nc; ++c) {
                const float* e = &one[(size_t) c * rows];
                const float* v = &b[(size_t) c * rows];
                if (K == 0) {
                    top_bad += std::memcmp(e, v, (size_t) rows * 4) != 0;
                    continue;
                }
                const std::vector<int> te = top_ids(e, rows, K), tv = top_ids(v, rows, K);
                for (int i = 0; i < K; ++i) top_bad += te[(size_t) i] != tv[(size_t) i] || !same_bits(e[te[(size_t) i]], v[tv[(size_t) i]]);
                const float kth = e[te[(size_t) K - 1]];
                for (int r = 0; r < rows; ++r) {
                    if (same_bits(e[r], v[r])) { ++n_exact; continue; }
                    below += !(v[r] >= e[r]);
                    above_kth += !(v[r] < kth);
                }
            }
            rescored[(size_t) ki * (kMaxT + 1) + nc] = (double) n_exact / nc;
            const bool bad = top_bad || below || above_kth || width_bad;
            if (bad || nc == 1 || nc == 8 || nc == 9 || nc == 16) {
                if (K == 0)
                    std::printf("q80p_vhead K 0 ncols %2d: %s (columns not exact %ld, differs from solo %d)\n",
                                nc, bad ? "FAIL" : "ok", top_bad, (int) width_bad);
                else
                    std::printf("q80p_vhead K %2d ncols %2d: %s (top-K diff %ld, below exact %ld, >= K-th %ld, differs from solo %d; exact/col %.0f)\n",
                                K, nc, bad ? "FAIL" : "ok", top_bad, below, above_kth, (int) width_bad,
                                rescored[(size_t) ki * (kMaxT + 1) + nc]);
            }
            if (bad) fail = 1;
        }
        if (K == 0) continue;
        ck(cudaMemcpyAsync(y0, one.data(), one.size() * 4, cudaMemcpyHostToDevice, s), "exact up");
        k::q80p_vhead(wp, xq, y1, kNin, rows, kMaxT, kd, scratch, s);
        int *o0 = nullptr, *o1 = nullptr, *qd = nullptr;
        float *p0 = nullptr, *p1 = nullptr;
        ck(cudaMalloc((void**) &o0, kMaxT * 4), "o0");
        ck(cudaMalloc((void**) &o1, kMaxT * 4), "o1");
        ck(cudaMalloc((void**) &qd, kMaxT * 4), "qd");
        ck(cudaMalloc((void**) &p0, kMaxT * 4), "p0");
        ck(cudaMalloc((void**) &p1, kMaxT * 4), "p1");
        long draws = 0, differ = 0;
        for (int trial = 0; trial < 48; ++trial) {
            k::SamplerParams sp;
            const int tk[4] = {1, 2, 5, K};
            sp.greedy = trial == 0;
            sp.temperature = trial == 0 ? 0.0f : (trial % 3 == 0 ? 0.6f : 1.0f);
            sp.top_k = std::min(K, tk[trial % 4]);
            sp.top_p = trial % 2 ? 0.95f : 1.0f;
            sp.min_p = trial % 5 == 1 ? 0.05f : 0.0f;
            sp.seed = 1000 + (uint64_t) trial;
            sp.counter = (uint64_t) trial * 16;
            std::vector<int> q(kMaxT);
            for (int c = 0; c < kMaxT; ++c) q[(size_t) c] = top_ids(&one[(size_t) c * rows], rows, std::min(K, 3))[(size_t) std::min(K, 3) - 1];
            ck(cudaMemcpyAsync(qd, q.data(), kMaxT * 4, cudaMemcpyHostToDevice, s), "q up");
            k::sample_tokens_probe(y0, kMaxT, rows, nullptr, 0, sp, o0, qd, kMaxT, p0, s);
            k::sample_tokens_probe(y1, kMaxT, rows, nullptr, 0, sp, o1, qd, kMaxT, p1, s);
            int h0[kMaxT], h1[kMaxT];
            float f0[kMaxT], f1[kMaxT];
            ck(cudaMemcpyAsync(h0, o0, sizeof h0, cudaMemcpyDeviceToHost, s), "o0 down");
            ck(cudaMemcpyAsync(h1, o1, sizeof h1, cudaMemcpyDeviceToHost, s), "o1 down");
            ck(cudaMemcpyAsync(f0, p0, sizeof f0, cudaMemcpyDeviceToHost, s), "p0 down");
            ck(cudaMemcpyAsync(f1, p1, sizeof f1, cudaMemcpyDeviceToHost, s), "p1 down");
            ck(cudaStreamSynchronize(s), "sample sync");
            for (int c = 0; c < kMaxT; ++c) {
                ++draws;
                differ += h0[c] != h1[c] || (!sp.greedy && !same_bits(f0[c], f1[c]));
            }
        }
        std::printf("sampler K %2d (ncols=%d): %ld draws, %ld differ\n", K, kMaxT, draws, differ);
        if (differ) fail = 1;
        cudaFree(o0); cudaFree(o1); cudaFree(qd); cudaFree(p0); cudaFree(p1);
    }

    // ---- 4. Multi-card split head across ncols = 1..8
    for (const int r0 : {rows - rows / 5, split_rows}) {
        const int r1 = rows - r0;
        void *wq = nullptr, *scr1 = nullptr, *list = nullptr, *link = nullptr, *input = nullptr, *xq1 = nullptr;
        int* kd1 = nullptr;
        float* y2 = nullptr;
        ck(cudaMalloc(&wq, (size_t) r1 * kRb), "share");
        ck(cudaMemcpyAsync(wq, (const uint8_t*) wp + (size_t) r0 * kRb, (size_t) r1 * kRb, cudaMemcpyDeviceToDevice, s),
           "share copy");
        ck(cudaMalloc((void**) &y2, (size_t) kSplitMaxT * r1 * 4), "y2");
        ck(cudaMalloc(&scr1, k::q80p_vhead_scratch_bytes()), "scratch1");
        ck(cudaMemset(scr1, 0, k::q80p_vhead_scratch_bytes()), "scratch1 zero");
        ck(cudaHostAlloc(&list, k::q80p_vhead_list_bytes(kSplitMaxT, r1), cudaHostAllocMapped | cudaHostAllocPortable), "list");
        ck(cudaHostAlloc(&link, k::q80p_vhead_link_bytes(), cudaHostAllocMapped | cudaHostAllocPortable), "link");
        std::memset(link, 0, k::q80p_vhead_link_bytes());
        ck(cudaHostAlloc(&input, k::q80p_vhead_input_bytes(kNin, kSplitMaxT), cudaHostAllocMapped | cudaHostAllocPortable), "in");
        ck(cudaMalloc(&xq1, k::native_q8_1_bytes(kNin, kSplitMaxT)), "xq1");
        ck(cudaMalloc((void**) &kd1, sizeof(int)), "k1");
        unsigned seq = 0;
        auto split_head = [&](int nc) {
            ck(cudaStreamSynchronize(s), "seq sync");
            ((volatile unsigned*) link)[0] = ++seq;
            k::q80p_vhead_post(xq, kNin, nc, kd, input, link, s);
            k::q80p_vhead(wp, xq, y1, kNin, rows, nc, kd, scratch, s, r0, (unsigned*) link);
            k::q80p_vhead_fetch(input, link, xq1, kd1, kNin, nc, scr1, s);
            k::q80p_vhead(wq, xq1, y2, kNin, r1, nc, kd1, scr1, s, -1, nullptr, (const unsigned*) link);
            k::q80p_vhead_list(y2, r1, nc, kd1, scr1, list, link, s);
            k::q80p_vhead_merge(y1, rows, r0, nc, r1, kd, list, link, s);
        };
        for (int K : {1, 20, 64, 0}) {
            ck(cudaMemcpyAsync(kd, &K, sizeof(int), cudaMemcpyHostToDevice, s), "k up");
            for (int nc = 1; nc <= kSplitMaxT; ++nc) {
                split_head(nc);
                std::vector<float> b((size_t) nc * rows);
                ck(cudaMemcpyAsync(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost, s), "split");
                ck(cudaStreamSynchronize(s), "split sync");
                if (k::q80p_vhead_link_failed(link)) { std::printf("split head K %d ncols %d: the link failed\n", K, nc); fail = 1; }
                long top_bad = 0, bad_entry = 0, listed = 0;
                for (int c = 0; c < nc; ++c) {
                    const float* e = &one[(size_t) c * rows];
                    const float* v = &b[(size_t) c * rows];
                    listed += ((const unsigned*) list)[c];
                    if (K == 0) {
                        top_bad += std::memcmp(e, v, (size_t) rows * 4) != 0;
                        continue;
                    }
                    const std::vector<int> te = top_ids(e, rows, K), tv = top_ids(v, rows, K);
                    for (int i = 0; i < K; ++i)
                        top_bad += te[(size_t) i] != tv[(size_t) i] || !same_bits(e[te[(size_t) i]], v[tv[(size_t) i]]);
                    const float kth = e[te[(size_t) K - 1]];
                    for (int r = 0; r < rows; ++r) {
                        if (same_bits(e[r], v[r])) continue;
                        if (r >= r0) { bad_entry += !(std::isinf(v[r]) && v[r] < 0.0f); continue; }
                        bad_entry += !(v[r] >= e[r]) || !(v[r] < kth);
                    }
                }
                const bool bad = top_bad || bad_entry;
                if (bad || nc == 1 || nc == kSplitMaxT)
                    std::printf("split head K %2d ncols %d (rows %d + %d): %s (top-K diff %ld, bad entries %ld; listed/col %.0f)\n",
                                K, nc, r0, r1, bad ? "FAIL" : "ok", top_bad, bad_entry, (double) listed / nc);
                if (bad) fail = 1;
            }
        }
        cudaFree(wq); cudaFree(y2); cudaFree(scr1); cudaFree(xq1); cudaFree(kd1); cudaFreeHost(list); cudaFreeHost(link);
        cudaFreeHost(input);
    }

    // ---- 5. cold microbench across 1, 2, 4, 8, 12, 16 columns
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    void* flush = nullptr;
    ck(cudaMalloc(&flush, 256u << 20), "flush");
    const double mb8 = (double) hw.size() / 1e6, mbs = (double) rows * (size_t) (26 * kBpr) / 1e6;
    for (int nc : {1, 2, 4, 8, 12, 16}) {
        float tot[5] = {0, 0, 0, 0, 0};
        for (int it = 0; it < iters; ++it)
            for (int v = 0; v < 5; ++v) {
                const int K = v == 2 ? 1 : v == 3 ? 20 : 64;
                if (v >= 2) ck(cudaMemcpyAsync(kd, &K, sizeof(int), cudaMemcpyHostToDevice, s), "k up");
                ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                cudaEventRecord(e0, s);
                if (v == 0) {
                    k::native_mmvq(8, w8, xq, y0, kNin, rows, nc, s);
                } else if (v == 1) {
                    k::q80p_mmvq(wp, xq, y1, kNin, rows, nc, s);
                } else {
                    k::q80p_vhead(wp, xq, y1, kNin, rows, nc, kd, scratch, s);
                }
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                tot[v] += ms;
            }
        double u[5];
        for (int v = 0; v < 5; ++v) u[v] = 1e3 * tot[v] / iters;
        std::printf("cold ncols %2d: native_mmvq Q8_0 %6.1f us (%4.0f GB/s) | planes exact %6.1f us (%4.0f GB/s) | two-stage K1 "
                    "%6.1f K20 %6.1f K64 %6.1f us (screen %4.0f GB/s at K20)\n", nc, u[0], 1e3 * mb8 / u[0], u[1],
                    1e3 * mb8 / u[1], u[2], u[3], u[4], 1e3 * mbs / u[3]);
    }
    cudaFree(w8); cudaFree(wp); cudaFree(xq); cudaFree(xf); cudaFree(y0); cudaFree(y1);
    cudaFree(kd); cudaFree(scratch); cudaFree(flush);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    return fail;
}

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 248320;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 5;
    int fail = 0;
    fail |= run_width(2048, rows, iters);
    fail |= run_width(2560, rows, iters);
    std::printf("%s\n", fail ? "q80_vhead_parity: FAIL" : "q80_vhead_parity: OK (2048 & 2560, ncols 1..16)");
    return fail;
}
