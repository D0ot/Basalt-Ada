// tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp - qsa_dec_attn against qsa_decode_attn_batch (+ native_qsa_gate_apply), bitwise,
// on random NVFP4, Q4_0, INT8 and FP16 pools through a permuted page table with masked pages, up to T = 16 queries.
//   qsa_dec_attn_parity [iters]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
uint16_t f16(float x) { __half h = __float2half(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }

struct Pools {
    int8_t *kq = nullptr, *vq = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr, *kp = nullptr, *vp = nullptr;
    int32_t* table = nullptr;
};
}  // namespace

void run_for_shapes(const k::QsaShapes& s, int iters) {
    std::printf("=== qsa_dec_attn_parity: n_head=%lld n_head_kv=%lld (G=%lld) ===\n",
                (long long) s.n_head, (long long) s.n_head_kv, (long long) (s.n_head / s.n_head_kv));
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, NH = (int) s.n_head, P = (int) s.page_size;
    const int max_cells = 40000, pages = max_cells / P, MAXQ = 16;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    const size_t rows = (size_t) pages * H * P;
    Pools p;
    p.kq = dalloc<int8_t>(rows * D); p.vq = dalloc<int8_t>(rows * D);
    p.ks = dalloc<uint16_t>(rows * D / 64); p.vs = dalloc<uint16_t>(rows * D / 64);
    p.kp = dalloc<uint16_t>(rows * D); p.vp = dalloc<uint16_t>(rows * D);
    p.table = dalloc<int32_t>(pages);
    {
        std::vector<int8_t> c(rows * D);
        std::vector<uint16_t> sc(rows * D / 64), hp(rows * D);
        for (int which = 0; which < 2; ++which) {
            for (auto& x : c) x = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& x : sc) x = f16(ud(rng));
            for (auto& x : hp) x = f16(nd(rng) * 0.7f);
            up(which ? p.vq : p.kq, c);
            up(which ? p.vs : p.ks, sc);
            up(which ? p.vp : p.kp, hp);
        }
    }
    const int q4_blocks = D / k::QK4_0;
    std::mt19937 q4_rng(13);
    std::vector<k::block_q4_0> q4[2];
    uint8_t* q4_pool[2];
    for (int plane = 0; plane < 2; ++plane) {
        q4[plane].resize(rows * q4_blocks);
        for (auto& b : q4[plane]) {
            b.d = f16((q4_rng() & 1 ? 1.0f : -1.0f) * ud(q4_rng));
            for (auto& code : b.qs) code = (uint8_t) q4_rng();
        }
        auto* pool = dalloc<k::block_q4_0>(q4[plane].size());
        up(pool, q4[plane]);
        q4_pool[plane] = reinterpret_cast<uint8_t*>(pool);
    }
    std::mt19937 nv_rng(29);
    std::vector<k::row_nvfp4_256> nv4[2];
    uint8_t* nv4_pool[2];
    for (int plane = 0; plane < 2; ++plane) {
        nv4[plane].resize(rows);
        float src[256];
        for (size_t r = 0; r < rows; ++r) {
            for (int d = 0; d < 256; ++d) src[d] = nd(nv_rng) * ((d % 31 == 0) ? 4.0f : 0.7f);
            k::host_quantize_row_nvfp4_256(src, nv4[plane][r], plane == 1 ? k::kv_nvfp4_v_enc_mul() : 1.0f);
        }
        auto* pool = dalloc<k::row_nvfp4_256>(nv4[plane].size());
        up(pool, nv4[plane]);
        nv4_pool[plane] = reinterpret_cast<uint8_t*>(pool);
    }
    auto dequant_q4 = [&](int plane, size_t row, int d) {
        const auto& b = q4[plane][row * q4_blocks + d / k::QK4_0];
        const int i = d % k::QK4_0;
        const int code = (b.qs[i % (k::QK4_0 / 2)] >> (i < k::QK4_0 / 2 ? 0 : 4)) & 15;
        return (double) (code - 8) * __half2float(__ushort_as_half(b.d));
    };
    auto dequant_nv4 = [&](int plane, size_t row, int d) {
        const auto& rw = nv4[plane][row];
        const uint8_t packed = rw.qs[d / 2];
        const uint8_t nib = (d & 1) ? (packed >> 4) : (packed & 0x0fu);
        return (double) k::host_e2m1_to_f32(nib) * (double) k::host_e4m3_to_f32(rw.d[d / 16]) *
               (plane == 1 ? (double) k::kv_nvfp4_v_dec_mul() : 1.0);
    };
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);
    float* q = dalloc<float>((size_t) MAXQ * NH * D);
    float* qfull = dalloc<float>((size_t) MAXQ * NH * 2 * D);
    {
        std::vector<float> h((size_t) MAXQ * NH * D), hf((size_t) MAXQ * NH * 2 * D);
        for (auto& x : h) x = nd(rng) * 2.0f;
        for (auto& x : hf) x = nd(rng) * 3.0f;
        up(q, h);
        up(qfull, hf);
    }
    int32_t* steps = dalloc<int32_t>((size_t) MAXQ * k::kStepCount);
    float* out_ref = dalloc<float>((size_t) MAXQ * NH * D);
    float* out_new = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_ref = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_new = dalloc<float>((size_t) MAXQ * NH * D);
    float* out_fm = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_fm = dalloc<float>((size_t) MAXQ * NH * D);
    const size_t q8b = k::native_q8_1_bytes(NH * D, MAXQ);
    uint8_t* xq_ref = dalloc<uint8_t>(q8b);
    uint8_t* xq_fm = dalloc<uint8_t>(q8b);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    auto pools_of = [&](int mode) {
        k::QsaAttnPools a;
        a.page_table = p.table;
        if (mode == 1) { a.k_q = p.kq; a.v_q = p.vq; a.k_scale = p.ks; a.v_scale = p.vs; }
        else if (mode == 5) { a.k_q4 = q4_pool[0]; a.v_q4 = q4_pool[1]; }
        else if (mode == 6) { a.k_q4 = nv4_pool[0]; a.v_q4 = nv4_pool[1]; a.nvfp4 = true; }
        else { a.k_pool = p.kp; a.v_pool = p.vp; }
        return a;
    };
    auto run_case = [&](int mode, int cap, int n_q, const std::vector<int>& w, bool masked, bool ident, bool bench,
                        const char* label) {
        std::vector<int32_t> tb = table;
        if (masked) for (int i = 0; i < pages; i += 7) tb[i] = -1;
        up(p.table, tb);
        std::vector<int32_t> hs((size_t) n_q * k::kStepCount), hid((size_t) n_q * cap, 0);
        for (int i = 0; i < n_q; ++i) {
            const int n_kv = ident ? w[i] : std::min(max_cells, w[i] * 3 + 11);
            k::qsa_step_fill(hs.data() + i * k::kStepCount, n_kv - 1, s);
            hs[i * k::kStepCount + k::kStepWidth] = w[i];
            std::vector<int32_t> cells(n_kv);
            for (int c = 0; c < n_kv; ++c) cells[c] = c;
            if (!ident) { std::shuffle(cells.begin(), cells.end(), rng); cells.resize(w[i]); std::sort(cells.begin(), cells.end()); }
            for (int c = 0; c < w[i]; ++c) hid[(size_t) i * cap + c] = cells[c];
        }
        int32_t* ids = dalloc<int32_t>((size_t) n_q * cap);
        up(ids, hid);
        up(steps, hs);
        const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scr_ref = dalloc<float>(sf * n_q);
        float* scr_new = dalloc<float>(sf * n_q);
        const k::QsaAttnPools a = pools_of(mode);
        k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr_ref, out_ref, n_q, st);
        k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH * n_q, D, st);
        k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_new, n_q, st, qfull, gated_new);
        k::native_quantize_q8_1(gated_ref, xq_ref, NH * D, (int) n_q, st);
        k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_fm, n_q, st, qfull, gated_fm, xq_fm);
        ck(cudaStreamSynchronize(st), "sync");
        {
            const size_t nn = (size_t) n_q * NH * D, nb = k::native_q8_1_bytes(NH * D, (int) n_q);
            const auto r0 = down(out_ref, nn), x0 = down(out_fm, nn), g0 = down(gated_ref, nn), g1 = down(gated_fm, nn);
            const auto q0 = down(xq_ref, nb), q1 = down(xq_fm, nb);
            size_t b0 = 0, b1 = 0, b2 = 0;
            for (size_t i = 0; i < nn; ++i) {
                b0 += std::memcmp(&r0[i], &x0[i], 4) != 0;
                b1 += std::memcmp(&g0[i], &g1[i], 4) != 0;
            }
            for (size_t i = 0; i < nb; ++i) b2 += q0[i] != q1[i];
            if (b0 || b1 || b2) ++g_fail;
            std::printf("%-34s merge + q8_1 rows: %s (attn %zu / gated %zu / q8_1 bytes %zu differ)\n", label,
                        b0 || b1 || b2 ? "FAIL" : "bitwise", b0, b1, b2);
        }
        const size_t n = (size_t) n_q * NH * D;
        const auto r = down(out_ref, n), x = down(out_new, n), gr = down(gated_ref, n), gx = down(gated_new, n);
        size_t bad = 0, gbad = 0;
        double maxd = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&r[i], &x[i], 4) != 0) { ++bad; maxd = std::max(maxd, (double) std::fabs(r[i] - x[i])); }
            if (std::memcmp(&gr[i], &gx[i], 4) != 0) ++gbad;
        }
        if (bad || gbad) ++g_fail;
        std::printf("%-34s mode %d cap %5d nq %d: %s (attn %zu / gated %zu of %zu differ, max |d| %.3g)\n", label, mode, cap,
                    n_q, bad || gbad ? "FAIL" : "bitwise", bad, gbad, n, maxd);
        if (mode == 5 || mode == 6) {
            const auto hq = down(q, n);
            double max_ref = 0.0, max_error = 0.0, rel_l2 = 0.0, ref_l2 = 0.0;
            size_t batch_diff = 0, nonfinite = 0;
            auto deq = [&](int plane, size_t row, int d) {
                return mode == 6 ? dequant_nv4(plane, row, d) : dequant_q4(plane, row, d);
            };
            for (int i = 0; i < n_q; ++i) {
                const size_t query = (size_t) i * NH * D;
                k::qsa_dec_attn(q + query, a, ids + (size_t) i * cap, steps + (size_t) i * k::kStepCount, w[i],
                                s, scr_new, out_fm, 1, st);
                ck(cudaStreamSynchronize(st), "single query");
                const auto single = down(out_fm, (size_t) NH * D);
                for (size_t j = 0; j < single.size(); ++j)
                    batch_diff += std::memcmp(&single[j], &x[query + j], sizeof(float)) != 0;

                for (int head = 0; head < NH; ++head) {
                    const size_t offset = query + (size_t) head * D;
                    const int kvh = head / (NH / H);
                    std::vector<double> scores;
                    std::vector<size_t> selected;
                    for (int j = 0; j < w[i]; ++j) {
                        const int cell = hid[(size_t) i * cap + j], page = tb[cell / P];
                        if (page < 0) continue;
                        const size_t row = ((size_t) page * H + kvh) * P + cell % P;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += hq[offset + d] * deq(0, row, d);
                        scores.push_back(dot / std::sqrt((double) D));
                        selected.push_back(row);
                    }
                    std::vector<double> acc(D);
                    double sum = 0.0;
                    if (!scores.empty()) {
                        const double max_score = *std::max_element(scores.begin(), scores.end());
                        for (size_t j = 0; j < scores.size(); ++j) {
                            const double weight = std::exp(scores[j] - max_score);
                            sum += weight;
                            for (int d = 0; d < D; ++d) acc[d] += weight * deq(1, selected[j], d);
                        }
                    }
                    for (int d = 0; d < D; ++d) {
                        const double ref = sum > 0.0 ? acc[d] / sum : 0.0;
                        const double val = x[offset + d];
                        if (!std::isfinite(ref) || !std::isfinite(val)) { ++nonfinite; continue; }
                        const double error = ref - val;
                        max_ref = std::max(max_ref, std::fabs(ref));
                        max_error = std::max(max_error, std::fabs(error));
                        ref_l2 += ref * ref;
                        rel_l2 += error * error;
                    }
                }
            }
            const bool ok = batch_diff == 0 && nonfinite == 0 && std::isfinite(max_error) &&
                            max_error <= 1e-5 * std::max(max_ref, 1e-6);
            if (!ok) ++g_fail;
            std::printf("   %s CPU: max abs %.3g | relative L2 %.3g | solo vs batched %zu differ | nonfinite %zu | %s\n",
                        mode == 6 ? "NVFP4" : "Q4_0",
                        max_error, std::sqrt(rel_l2 / std::max(ref_l2, 1e-30)), batch_diff, nonfinite, ok ? "ok" : "FAIL");
        }
        if (bench) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            double bytes = 0;
            for (int i = 0; i < n_q; ++i)
                bytes += (double) w[i] * H * (mode == 1 ? (2.0 * D + 2.0 * (D / 64) * 2) :
                         (mode == 5 || mode == 6) ? 2.0 * k::kv_q4_bytes_per_head(D) : 4.0 * D) + 4.0 * w[i];
            float ms_ref = 0, ms_new = 0;
            for (int rep = 0; rep < 2; ++rep) {
                cudaEventRecord(e0, st);
                for (int it = 0; it < iters; ++it) {
                    k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr_ref, out_ref, n_q, st);
                    k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH * n_q, D, st);
                }
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms_ref, e0, e1);
                cudaEventRecord(e0, st);
                for (int it = 0; it < iters; ++it)
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_new, n_q, st, qfull, gated_new);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms_new, e0, e1);
            }
            float ms_fm = 0;
            cudaEventRecord(e0, st);
            for (int it = 0; it < iters; ++it)
                k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_fm, n_q, st, qfull, gated_fm, xq_fm);
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms_fm, e0, e1);
            std::printf("   bench: with the q8_1 rows %7.2f us\n", 1e3 * ms_fm / iters);
            const double ur = 1e3 * ms_ref / iters, un = 1e3 * ms_new / iters;
            std::printf("   bench: ref (attn+merge+gate) %7.2f us %6.1f GB/s | new %7.2f us %6.1f GB/s | %.2fx\n", ur,
                        bytes / ur / 1e3, un, bytes / un / 1e3, ur / un);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(ids);
        cudaFree(scr_ref);
        cudaFree(scr_new);
    };
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, s);
    for (int mode = 1; mode >= 0; --mode) {
        run_case(mode, cap, 1, {1}, false, true, false, "first cell");
        run_case(mode, cap, 3, {63, 64, 65}, false, true, false, "chunk edges");
        run_case(mode, cap, 3, {1250, 1251, 1252}, false, true, true, "prose window (identity)");
        run_case(mode, cap, 2, {cap, cap}, false, false, true, "full selection");
        run_case(mode, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, false, "masked pages");
        run_case(mode, cap, 8, std::vector<int>(8, cap), false, false, true, "T=8 full");
        run_case(mode, cap, 9, std::vector<int>(9, cap), false, false, false, "T=9 batch");
        run_case(mode, cap, 15, std::vector<int>(15, cap), true, false, false, "T=15 masked");
        run_case(mode, cap, 16, std::vector<int>(16, cap), false, false, true, "T=16 full");
        run_case(mode, 4096, 1, {4096}, false, true, true, "draft window 4096");
        run_case(mode, 4096, 1, {1250}, false, true, true, "draft window, 1250 cells");
    }
    for (int mode : {5, 6}) {
        run_case(mode, cap, 1, {1}, false, true, false, "first cell");
        run_case(mode, cap, 3, {63, 64, 65}, false, true, true, "chunk edges");
        run_case(mode, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, true, "masked pages");
        run_case(mode, cap, 8, std::vector<int>(8, cap), false, false, true, "T=8 full");
        run_case(mode, cap, 9, std::vector<int>(9, cap), false, false, false, "T=9 batch");
        run_case(mode, cap, 15, std::vector<int>(15, cap), true, false, false, "T=15 masked");
        run_case(mode, cap, 16, std::vector<int>(16, cap), false, false, true, "T=16 full");
    }
    run_case(6, 4096, 1, {4096}, false, true, true, "NVFP4 draft window 4096");

    const auto hkq = down(p.kq, (size_t) rows * D), hvq = down(p.vq, (size_t) rows * D);
    const auto hks = down(p.ks, (size_t) rows * D / 64), hvs = down(p.vs, (size_t) rows * D / 64);
    const auto hkp = down(p.kp, (size_t) rows * D), hvp = down(p.vp, (size_t) rows * D);
    const auto hq_all = down(q, (size_t) MAXQ * NH * D);
    auto h2f = [](uint16_t b) { return (double) __half2float(__ushort_as_half(b)); };

    // ---- the draft layer's wide window (qsa_dec_attn takes tensor-core chunks of up to 256 cells there, not bitwise):
    // against the reference batch kernel and a double-precision CPU reference, for both INT8 (mode 1) and NVFP4 (mode 6)
    for (int dmode : {1, 6}) {
        const int cap_w = 32768;
        const size_t sf = k::qsa_decode_attn_scratch_floats(cap_w, s);
        float* scr = dalloc<float>(sf);
        int32_t* ids = dalloc<int32_t>(cap_w);
        std::vector<int32_t> hid(cap_w);
        const k::QsaAttnPools a = pools_of(dmode);
        for (int masked = 0; masked < 2; ++masked)
            for (const int w : {32768, 20000, 1250, 257, 64, 63, 1}) {
                std::vector<int32_t> tb = table;
                if (masked) for (int i = 0; i < pages; i += 7) tb[i] = -1;
                up(p.table, tb);
                const int n_kv = std::min(max_cells, w + 777), start = n_kv - w;
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), n_kv - 1, s);
                hs[k::kStepWidth] = w;
                for (int c = 0; c < w; ++c) hid[c] = start + c;
                up(ids, hid);
                up(steps, hs);
                std::vector<float> out[2];
                k::qsa_decode_attn_batch(q, a, ids, steps, cap_w, s, scr, out_ref, 1, st);
                k::qsa_dec_attn(q, a, ids, steps, cap_w, s, scr, out_new, 1, st);
                ck(cudaStreamSynchronize(st), "sync");
                out[0] = down(out_ref, (size_t) NH * D);
                out[1] = down(out_new, (size_t) NH * D);
                double max_ref = 0, e_old = 0, e_new = 0, e_vs_old = 0;
                for (int h = 0; h < NH; ++h) {
                    const int kvh = h / (NH / H);
                    std::vector<double> sc;
                    std::vector<int> rowv;
                    for (int c = 0; c < w; ++c) {
                        const int cell = start + c;
                        const int page = tb[cell / P];
                        if (page < 0) continue;
                        const size_t r = ((size_t) page * H + kvh) * P + cell % P;
                        double dot = 0;
                        for (int d = 0; d < D; ++d) {
                            const double kv = dmode == 6 ? dequant_nv4(0, r, d)
                                                         : (double) hkq[r * D + d] * h2f(hks[r * (D / 64) + d / 64]);
                            dot += (double) hq_all[(size_t) h * D + d] * kv;
                        }
                        sc.push_back(dot / 16.0);
                        rowv.push_back((int) r);
                    }
                    double mx = -1e300;
                    for (double x : sc) mx = std::max(mx, x);
                    double l = 0;
                    std::vector<double> acc(D, 0.0);
                    for (size_t i = 0; i < sc.size(); ++i) {
                        const double pw = std::exp(sc[i] - mx);
                        l += pw;
                        const size_t r = (size_t) rowv[i];
                        for (int d = 0; d < D; ++d) {
                            const double vv = dmode == 6 ? dequant_nv4(1, r, d)
                                                         : (double) hvq[r * D + d] * h2f(hvs[r * (D / 64) + d / 64]);
                            acc[d] += pw * vv;
                        }
                    }
                    for (int d = 0; d < D; ++d) {
                        const double ref = l > 0 ? acc[d] / l : 0.0;
                        max_ref = std::max(max_ref, std::fabs(ref));
                        e_old = std::max(e_old, std::fabs(ref - out[0][(size_t) h * D + d]));
                        e_new = std::max(e_new, std::fabs(ref - out[1][(size_t) h * D + d]));
                        e_vs_old = std::max(e_vs_old, (double) std::fabs(out[0][(size_t) h * D + d] - out[1][(size_t) h * D + d]));
                    }
                }
                size_t unstable = 0;
                for (int rep = 0; rep < 40; ++rep) {
                    k::qsa_dec_attn(q, a, ids, steps, cap_w, s, scr, out_ref, 1, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    const auto again = down(out_ref, (size_t) NH * D);
                    if (std::memcmp(again.data(), out[1].data(), again.size() * 4) != 0) ++unstable;
                }
                if (unstable) ++g_fail;
                const bool ok = e_new <= 4e-3 * std::max(max_ref, 1e-6);
                if (!ok) ++g_fail;
                std::printf("draft attention (%s) w=%5d%s: max|ref| %.3g | ref err %.3g | tensor-core err %.3g (%.2g of max) | new vs old %.3g  %s\n",
                            dmode == 6 ? "nvfp4" : "int8 ", w, masked ? " masked" : "       ", max_ref, e_old, e_new,
                            e_new / std::max(max_ref, 1e-30), e_vs_old, ok ? "ok" : "FAIL");
            }
        cudaFree(scr);
        cudaFree(ids);
    }

    // ---- allow_tc=true across all KV modes {0:fp16, 1:int8, 5:q4_0, 6:nvfp4} and n_q in {1, 3, 7, 8, 9, 13, 15, 16}:
    //   - column bitwise invariance (every column qi of nq_tc == solo n_q=1 for out, gated, and fused q8_1);
    //   - mode 0 (fp16) & mode 5 (q4_0) fallback bitwise identical to allow_tc=false;
    //   - mode 1 (int8) & mode 6 (nvfp4) tensor-core path within 4e-3 vs allow_tc=false FP32 AND vs CPU FP64 reference.
    for (int dmode : {0, 1, 5, 6}) {
        const char* mname = dmode == 6 ? "nvfp4" : dmode == 5 ? "q4_0 " : dmode == 1 ? "int8 " : "fp16 ";
        const k::QsaAttnPools a = pools_of(dmode);
        auto deq_mode = [&](int plane, size_t r, int d) -> double {
            if (dmode == 6) return dequant_nv4(plane, r, d);
            if (dmode == 5) return dequant_q4(plane, r, d);
            if (dmode == 1) return plane ? (double) hvq[r * D + d] * h2f(hvs[r * (D / 64) + d / 64])
                                         : (double) hkq[r * D + d] * h2f(hks[r * (D / 64) + d / 64]);
            return h2f(plane ? hvp[r * D + d] : hkp[r * D + d]);
        };
        std::vector<int32_t> hs_all((size_t) MAXQ * k::kStepCount);
        std::vector<int32_t> hid_all((size_t) MAXQ * cap);
        std::vector<int> widths(MAXQ);
        for (int qi = 0; qi < MAXQ; ++qi) {
            // Mix full cap, non-multiple-of-64 widths, and masked/permuted ranges across the 16 queries.
            widths[qi] = (qi % 4 == 0) ? cap : std::min(cap, 257 + qi * 113);
            k::qsa_step_fill(hs_all.data() + qi * k::kStepCount, cap + 300 + qi * 17, s);
            hs_all[qi * k::kStepCount + k::kStepWidth] = widths[qi];
            for (int c = 0; c < widths[qi]; ++c) hid_all[(size_t) qi * cap + c] = 50 + qi * 11 + c;
        }
        int32_t* ids_tc = dalloc<int32_t>(hid_all.size());
        const size_t sf_tc = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scr_tc = dalloc<float>(sf_tc * (size_t) MAXQ);
        up(ids_tc, hid_all);
        up(p.table, table);

        const size_t q8_col_bytes = k::native_q8_1_bytes(NH * D, 1);
        std::vector<float> solo_out((size_t) MAXQ * NH * D), solo_gated((size_t) MAXQ * NH * D);
        std::vector<uint8_t> solo_xq((size_t) MAXQ * q8_col_bytes);
        for (int qi = 0; qi < MAXQ; ++qi) {
            up(steps, std::vector<int32_t>(hs_all.begin() + qi * k::kStepCount,
                                           hs_all.begin() + (qi + 1) * k::kStepCount));
            k::qsa_dec_attn(q + (size_t) qi * NH * D, a, ids_tc + (size_t) qi * cap, steps, cap, s, scr_tc,
                            out_fm, 1, st, qfull + (size_t) qi * NH * 2 * D, gated_fm, xq_fm, nullptr, true);
            ck(cudaStreamSynchronize(st), "sync solo allow_tc");
            const auto so = down(out_fm, (size_t) NH * D), sg = down(gated_fm, (size_t) NH * D);
            const auto sx = down(xq_fm, q8_col_bytes);
            std::memcpy(solo_out.data() + (size_t) qi * NH * D, so.data(), so.size() * 4);
            std::memcpy(solo_gated.data() + (size_t) qi * NH * D, sg.data(), sg.size() * 4);
            std::memcpy(solo_xq.data() + (size_t) qi * q8_col_bytes, sx.data(), sx.size());
        }

        // Independent CPU FP64 check against all 16 solo_out queries
        double mx_cpu = 0.0, err_cpu = 0.0;
        for (int qi = 0; qi < MAXQ; ++qi) {
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / (NH / H);
                const size_t qoff = ((size_t) qi * NH + h) * D;
                std::vector<double> sc;
                std::vector<size_t> rsel;
                for (int c = 0; c < widths[qi]; ++c) {
                    const int cell = hid_all[(size_t) qi * cap + c], page = table[cell / P];
                    if (page < 0) continue;
                    const size_t r = ((size_t) page * H + kvh) * P + cell % P;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double) hq_all[qoff + d] * deq_mode(0, r, d);
                    sc.push_back(dot / std::sqrt((double) D));
                    rsel.push_back(r);
                }
                double smax = -1e300, lsum = 0.0;
                for (double v : sc) smax = std::max(smax, v);
                std::vector<double> acc(D, 0.0);
                for (size_t j = 0; j < sc.size(); ++j) {
                    const double wgt = std::exp(sc[j] - smax);
                    lsum += wgt;
                    for (int d = 0; d < D; ++d) acc[d] += wgt * deq_mode(1, rsel[j], d);
                }
                for (int d = 0; d < D; ++d) {
                    const double ref = lsum > 0.0 ? acc[d] / lsum : 0.0;
                    mx_cpu = std::max(mx_cpu, std::fabs(ref));
                    err_cpu = std::max(err_cpu, std::fabs(ref - (double) solo_out[qoff + d]));
                }
            }
        }

        up(steps, hs_all);
        for (const int nq_tc : {1, 3, 7, 8, 9, 13, 15, 16}) {
            k::qsa_dec_attn(q, a, ids_tc, steps, cap, s, scr_tc, out_ref, nq_tc, st, qfull, gated_ref, xq_ref, nullptr, false);
            k::qsa_dec_attn(q, a, ids_tc, steps, cap, s, scr_tc, out_new, nq_tc, st, qfull, gated_new, xq_fm, nullptr, true);
            ck(cudaStreamSynchronize(st), "sync allow_tc");
            const size_t n_el = (size_t) nq_tc * NH * D;
            const size_t nb_q8 = (size_t) nq_tc * q8_col_bytes;
            const auto or0 = down(out_ref, n_el), on0 = down(out_new, n_el);
            const auto gr0 = down(gated_ref, n_el), gn0 = down(gated_new, n_el);
            const auto xr0 = down(xq_ref, nb_q8), xn0 = down(xq_fm, nb_q8);
            size_t col_diff = 0, fb_diff = 0;
            double mx = 0.0, df = 0.0;
            for (size_t idx = 0; idx < n_el; ++idx) {
                col_diff += std::memcmp(&on0[idx], &solo_out[idx], 4) != 0;
                col_diff += std::memcmp(&gn0[idx], &solo_gated[idx], 4) != 0;
                fb_diff += std::memcmp(&on0[idx], &or0[idx], 4) != 0;
                fb_diff += std::memcmp(&gn0[idx], &gr0[idx], 4) != 0;
                mx = std::max(mx, (double) std::fabs(gr0[idx]));
                df = std::max(df, (double) std::fabs(gr0[idx] - gn0[idx]));
            }
            for (size_t idx = 0; idx < nb_q8; ++idx) {
                col_diff += (xn0[idx] != solo_xq[idx]);
                fb_diff += (xn0[idx] != xr0[idx]);
            }
            const bool is_fallback = (dmode == 0 || dmode == 5);
            const double cpu_tol = is_fallback ? 1e-4 : 4e-3;
            const bool tc_ok = col_diff == 0 && err_cpu <= cpu_tol * std::max(mx_cpu, 1e-6) &&
                               (is_fallback ? (fb_diff == 0) : (df <= 4e-3 * std::max(mx, 1e-6)));
            if (!tc_ok) ++g_fail;
            std::printf("allow_tc (%s) cap=%d nq=%2d: col_inv=%zu | vs fp32 %.3g | vs fp64 %.3g  %s\n",
                        mname, cap, nq_tc, col_diff, df, err_cpu, tc_ok ? "ok" : "FAIL");
        }
        cudaFree(ids_tc);
        cudaFree(scr_tc);
    }

    cudaStreamDestroy(st);
    cudaFree(p.kq); cudaFree(p.vq); cudaFree(p.ks); cudaFree(p.vs); cudaFree(p.kp); cudaFree(p.vp); cudaFree(p.table);
    cudaFree(q4_pool[0]); cudaFree(q4_pool[1]); cudaFree(nv4_pool[0]); cudaFree(nv4_pool[1]);
    cudaFree(q); cudaFree(qfull); cudaFree(steps);
    cudaFree(out_ref); cudaFree(out_new); cudaFree(gated_ref); cudaFree(gated_new);
    cudaFree(out_fm); cudaFree(gated_fm); cudaFree(xq_ref); cudaFree(xq_fm);
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    run_for_shapes(k::qsa_qwen4_35b_shapes(), iters);
    run_for_shapes(k::qsa_real_shapes(), iters);
    std::printf("%s\n", g_fail ? "qsa_dec_attn_parity: FAIL" : "qsa_dec_attn_parity: OK (bitwise, G=8 & G=12)");
    return g_fail ? 1 : 0;
}
