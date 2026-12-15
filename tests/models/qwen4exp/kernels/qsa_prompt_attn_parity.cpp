// tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp - the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16, Q4_0 and native NVFP4 pools with random codes, scales and queries; selections shaped like the prompt
// path's (the 2,051 widest, a recent window plus older cells that drift slowly from one query to the next).
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"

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
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

int run(const k::QsaShapes& s, int fmt, int64_t ctx, int64_t nq, int reps) {   // fmt 1 int8, 0 fp16, 2 q4_0, 3 nvfp4
    if (fmt == 2 || fmt == 3) {
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        if (major < 8) {
            std::printf("SKIP G=%lld %s ctx %lld: tensor-core kernel needs compute capability >= 8 (this device: %d)\n",
                        (long long) (s.n_head / s.n_head_kv), fmt == 3 ? "nvfp4" : "q4_0", (long long) ctx, major);
            return 0;
        }
    }
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // 144 B per row for both q4_0 and nvfp4
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 3) {
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        float src[256];
        for (auto* pool : {&k4, &v4})
            for (int64_t r = 0; r < rows; ++r) {
                for (int d = 0; d < 256; ++d) src[d] = nd(rng) * ((d % 29 == 0) ? 4.5f : 1.0f);
                k::row_nvfp4_256 row{};
                k::host_quantize_row_nvfp4_256(src, row, pool == &v4 ? k::kv_nvfp4_v_enc_mul() : 1.0f);
                std::memcpy(pool->data() + r * ROW4, &row, ROW4);
            }
    } else if (fmt == 2) {
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    k::QsaAttnPools pl;
    if (fmt == 2 || fmt == 3) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); pl.nvfp4 = (fmt == 3); }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    auto nv4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const auto* rw = reinterpret_cast<const k::row_nvfp4_256*>(pool.data() + row * ROW4);
        const uint8_t packed = rw->qs[d / 2];
        const uint8_t nib = (d & 1) ? (packed >> 4) : (packed & 0x0fu);
        return (double) k::host_e2m1_to_f32(nib) * (double) k::host_e4m3_to_f32(rw->d[d / 16]);
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
            std::exit(2);
        }
    };
    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    double err_old = 0, err_new = 0, ref_scale = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 3 ? nv4v(k4, row, d)
                                    : fmt == 2 ? q4v(k4, row, d)
                                    : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64])
                                               : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 3 ? nv4v(v4, row, d) * (double) k::kv_nvfp4_v_dec_mul()
                                    : fmt == 2 ? q4v(v4, row, d)
                                    : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64])
                                               : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
            }
        }
    }
    double diff = 0, scale = 0;
    bool all_finite = true;
    for (size_t i = 0; i < o.size(); ++i) {
        all_finite &= std::isfinite(o[i]) && std::isfinite(nw[i]);
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    bool same = true;
    const int64_t subs[][2] = {{5, 37}, {1, 1}, {3, 1}, {7, 13}, {17, 16}, {nq / 2 + 1, 65}, {nq - 7, 7}, {nq - 1, 1}, {0, 129}};
    for (const auto& sb : subs) {
        const int64_t at = sb[0], m = std::min<int64_t>(sb[1], nq - at);
        if (at < 0 || m <= 0) continue;
        float* d_sub = nullptr;
        ck(cudaMalloc(&d_sub, m * NH * HD * 4), "malloc");
        if (!k::qsa_prompt_attn_batch(d_q + at * NH * HD, pl, d_ids + at * cap, d_steps + at * k::kStepCount, cap, s, d_sub,
                                      m, nullptr))
            std::exit(2);
        std::vector<float> sub((size_t) (m * NH * HD));
        ck(cudaMemcpy(sub.data(), d_sub, sub.size() * 4, cudaMemcpyDeviceToHost), "down");
        const bool eq = std::memcmp(sub.data(), nw.data() + at * NH * HD, sub.size() * 4) == 0;
        if (!eq) std::printf("  batch of %lld queries from %lld differs from the full chunk\n", (long long) m, (long long) at);
        same &= eq;
        cudaFree(d_sub);
    }
    const bool fp16_tc = fmt != 2;
    const bool ok1 = all_finite && (fp16_tc ? err_new <= 1.5e-3 * ref_scale : err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale));
    const bool ok2 = all_finite && (fp16_tc ? diff <= 2e-3 * scale : diff <= 1e-4 * scale) && same;
    bool guards_ok = true;
    {
        k::QsaAttnPools bad_pl = pl;
        if (fmt == 2 || fmt == 3) bad_pl.k_q4 = pl.k_q4 + 4;
        else if (fmt == 1) bad_pl.k_q = pl.k_q + 4;
        else bad_pl.k_pool = pl.k_pool + 2;
        if (k::qsa_prompt_attn_batch(d_q, bad_pl, d_ids, d_steps, cap, s, d_new, 1, nullptr)) {
            std::printf("  FAIL: unaligned pool pointer was accepted\n");
            guards_ok = false;
        }
        // Mask ~half of query 0's selected pages (including full 16-cell tiles) and verify exact softmax masking
        // against both FP64 CPU reference and qsa_decode_attn_batch (masked pages must NOT dilute denominator).
        std::vector<int32_t> masked_tab = table;
        const int64_t w0 = steps[k::kStepWidth];
        for (int64_t c = 0; c < w0; ++c) {
            if ((c & 31) < 16) masked_tab[ids[c] / PS] = -1;
        }
        // Ensure at least one page remains unmasked so softmax output is non-trivial.
        if (w0 > 0) {
            const int64_t last_pg = ids[w0 - 1] / PS;
            masked_tab[last_pg] = table[last_pg];
        }
        int32_t* d_mtab = up(masked_tab);
        k::QsaAttnPools mpl = pl;
        mpl.page_table = d_mtab;
        float *d_mout = nullptr, *d_mref = nullptr;
        ck(cudaMalloc(&d_mout, NH * HD * 4), "malloc");
        ck(cudaMalloc(&d_mref, NH * HD * 4), "malloc");
        if (!k::qsa_prompt_attn_batch(d_q, mpl, d_ids, d_steps, cap, s, d_mout, 1, nullptr)) {
            std::printf("  FAIL: valid pool with masked page=-1 was refused\n");
            guards_ok = false;
        } else {
            k::qsa_decode_attn_batch(d_q, mpl, d_ids, d_steps, cap, s, scratch, d_mref, 1, nullptr);
            ck(cudaDeviceSynchronize(), "masked run");
            std::vector<float> hm((size_t) (NH * HD)), href((size_t) (NH * HD));
            ck(cudaMemcpy(hm.data(), d_mout, hm.size() * 4, cudaMemcpyDeviceToHost), "down");
            ck(cudaMemcpy(href.data(), d_mref, href.size() * 4, cudaMemcpyDeviceToHost), "down");
            double mdiff = 0.0, mscale = 0.0, mcpu_err = 0.0, mcpu_scale = 0.0;
            bool mfin = true;
            for (size_t idx = 0; idx < hm.size(); ++idx) {
                mfin &= std::isfinite(hm[idx]) && std::isfinite(href[idx]);
                mdiff = std::max(mdiff, (double) std::fabs(hm[idx] - href[idx]));
                mscale = std::max(mscale, (double) std::fabs(href[idx]));
            }
            for (int64_t h = 0; h < NH; ++h) {
                const int64_t kvh = h / (NH / NKV);
                std::vector<double> sco((size_t) w0, -1e300);
                double mx = -1e300;
                for (int64_t c = 0; c < w0; ++c) {
                    const int64_t cell = ids[c];
                    const int32_t pg = masked_tab[cell / PS];
                    if (pg < 0) continue;
                    const int64_t row = ((int64_t) pg * NKV + kvh) * PS + cell % PS;
                    double a = 0.0;
                    for (int64_t d = 0; d < HD; ++d) {
                        const double kv = fmt == 3 ? nv4v(k4, row, d)
                                        : fmt == 2 ? q4v(k4, row, d)
                                        : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64])
                                                   : h2f(kh[row * HD + d]);
                        a += (double) q[h * HD + d] * kv;
                    }
                    sco[c] = a / 16.0;
                    mx = std::max(mx, sco[c]);
                }
                double l = 0.0;
                for (int64_t c = 0; c < w0; ++c) {
                    if (masked_tab[ids[c] / PS] < 0) { sco[c] = 0.0; continue; }
                    sco[c] = std::exp(sco[c] - mx);
                    l += sco[c];
                }
                for (int64_t d = 0; d < HD; ++d) {
                    double a = 0.0;
                    for (int64_t c = 0; c < w0; ++c) {
                        const int64_t cell = ids[c];
                        const int32_t pg = masked_tab[cell / PS];
                        if (pg < 0) continue;
                        const int64_t row = ((int64_t) pg * NKV + kvh) * PS + cell % PS;
                        const double vv = fmt == 3 ? nv4v(v4, row, d) * (double) k::kv_nvfp4_v_dec_mul()
                                        : fmt == 2 ? q4v(v4, row, d)
                                        : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64])
                                                   : h2f(vh[row * HD + d]);
                        a += sco[c] * vv;
                    }
                    const double r = l > 0.0 ? a / l : 0.0;
                    mcpu_scale = std::max(mcpu_scale, std::fabs(r));
                    mcpu_err = std::max(mcpu_err, std::fabs((double) hm[h * HD + d] - r));
                }
            }
            const double m_tol = fp16_tc ? 2e-3 : 1e-4;
            if (!mfin || mdiff > m_tol * std::max(mscale, 1e-6) || mcpu_err > m_tol * std::max(mcpu_scale, 1e-6)) {
                std::printf("  FAIL: masked-page parity mismatch (fin=%d vs_dec=%.3g/%.3g vs_cpu=%.3g/%.3g)\n",
                            (int) mfin, mdiff, mscale, mcpu_err, mcpu_scale);
                guards_ok = false;
            }
        }
        // All-masked query: every page is -1 -> output must be finite zeros (no -INF - (-INF) NaN).
        std::vector<int32_t> all_masked(pages, -1);
        int32_t* d_amtab = up(all_masked);
        k::QsaAttnPools ampl = pl;
        ampl.page_table = d_amtab;
        if (!k::qsa_prompt_attn_batch(d_q, ampl, d_ids, d_steps, cap, s, d_mout, 1, nullptr)) {
            std::printf("  FAIL: valid pool with all pages=-1 was refused\n");
            guards_ok = false;
        } else {
            ck(cudaDeviceSynchronize(), "all-masked run");
            std::vector<float> hz((size_t) (NH * HD));
            ck(cudaMemcpy(hz.data(), d_mout, hz.size() * 4, cudaMemcpyDeviceToHost), "down");
            for (float v : hz) {
                if (!std::isfinite(v) || v != 0.0f) {
                    std::printf("  FAIL: all-masked page output was non-zero/non-finite (%g)\n", v);
                    guards_ok = false;
                    break;
                }
            }
        }
        cudaFree(d_amtab);
        cudaFree(d_mref);
        cudaFree(d_mout);
        cudaFree(d_mtab);
        if (fmt == 1 && NH == 16) {
            const int32_t cell = ids[0];
            const int64_t row = ((int64_t) table[cell / PS] * NKV + 0) * PS + cell % PS;
            uint16_t orig_ks = 0, orig_vs = 0;
            const uint16_t inf_scale = 0x7C00;
            ck(cudaMemcpy(&orig_ks, (const char*) pl.k_scale + row * 4 * 2, 2, cudaMemcpyDeviceToHost), "save ks");
            ck(cudaMemcpy(&orig_vs, (const char*) pl.v_scale + row * 4 * 2, 2, cudaMemcpyDeviceToHost), "save vs");
            ck(cudaMemcpy((char*) pl.k_scale + row * 4 * 2, &inf_scale, 2, cudaMemcpyHostToDevice), "poison ks");
            ck(cudaMemcpy((char*) pl.v_scale + row * 4 * 2, &inf_scale, 2, cudaMemcpyHostToDevice), "poison vs");
            float* d_union = nullptr;
            ck(cudaMalloc(&d_union, (size_t) nq * NH * HD * 4), "malloc");
            void* d_uscratch = nullptr;
            const uint64_t uscratch = k::qsa_prompt_union_scratch_bytes(nq);
            ck(cudaMalloc(&d_uscratch, uscratch), "malloc");
            if (!k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, d_union, nullptr, nullptr, nq, d_uscratch,
                                          uscratch, nullptr)) {
                std::printf("  FAIL: qsa_prompt_attn_union refused G=8 int8 pools\n");
                guards_ok = false;
            } else {
                ck(cudaDeviceSynchronize(), "union");
                std::vector<float> un((size_t) nq * NH * HD);
                ck(cudaMemcpy(un.data(), d_union, un.size() * 4, cudaMemcpyDeviceToHost), "down");
                for (float f : un) {
                    if (!std::isfinite(f)) {
                        std::printf("  FAIL: qsa_prompt_attn_union produced non-finite output on poisoned inf scale\n");
                        guards_ok = false;
                        break;
                    }
                }
            }
            ck(cudaMemcpy((char*) pl.k_scale + row * 4 * 2, &orig_ks, 2, cudaMemcpyHostToDevice), "restore ks");
            ck(cudaMemcpy((char*) pl.v_scale + row * 4 * 2, &orig_vs, 2, cudaMemcpyHostToDevice), "restore vs");
            cudaFree(d_union);
            cudaFree(d_uscratch);
        }
    }
    const char* fname = fmt == 3 ? "nvfp4" : fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16";
    std::printf("%s [G=%lld] %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); batch-independent %s; guards %s; %.3f -> %.3f ms per chunk (%.2fx)\n",
                (ok1 && ok2 && guards_ok) ? "PASS" : "FAIL", (long long) (NH / NKV), fname, (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, same ? "yes" : "NO", guards_ok ? "ok" : "FAIL", ms_old / reps, ms_new / reps, ms_old / ms_new);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    return (ok1 && ok2 && guards_ok) ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
    for (const k::QsaShapes& s : {k::qsa_qwen4_35b_shapes(), k::qsa_real_shapes()}) {
        std::printf("=== qsa_prompt_attn_parity: n_head=%lld n_head_kv=%lld (G=%lld) ===\n",
                    (long long) s.n_head, (long long) s.n_head_kv, (long long) (s.n_head / s.n_head_kv));
        fails += run(s, 1, ctx, nq, reps);
        fails += run(s, 0, ctx, nq, reps);   // FP16 KV
        fails += run(s, 2, ctx, nq, reps);   // Q4_0 KV
        fails += run(s, 3, ctx, nq, reps);   // Native NVFP4 KV (warp-pipelined Tensor-Core mode 2)
        fails += run(s, 2, 1500, std::min<int64_t>(nq, 1500), reps);
        fails += run(s, 3, 1500, std::min<int64_t>(nq, 1500), reps);
        fails += run(s, 1, 1500, std::min<int64_t>(nq, 1500), reps);
        fails += run(s, 1, 2100, std::min<int64_t>(nq, 256), reps);
    }
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
