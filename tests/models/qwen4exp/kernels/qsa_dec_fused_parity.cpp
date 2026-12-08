// tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp - qsa_dec_kv_post / qsa_dec_q_post against the separate kernels the verify
// window ran, across INT8, rotated Q4_0, native unrotated/rotated NVFP4, and FP32/FP8 E4M3 pooled indexer keys with a host copy.
// Checks bitwise parity for windows of 1..8 rows at every block phase, then measures the separate and fused stages.
//   qsa_dec_fused_parity [iters] [split] [fmt: 0=int8, 1=q4_0, 2=nvfp4, 3=nvfp4_rot] [idx_fp8: 0|1]
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_idx_fp8.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include <algorithm>
#include <bit>
#include <cuda_runtime.h>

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
template <typename T> size_t ndiff(const T* a, const T* b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return c;
}
template <typename T> void cpy(T* dst, const T* src, size_t n) { ck(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice), "cpy"); }

// one QSA layer's cache and indexer state, twice (reference, fused)
struct State {
    int8_t *kq, *vq, *hkq, *hvq;
    uint8_t *k4, *v4, *hk4, *hv4;
    uint16_t *ks, *vs, *hks, *hvs;
    float *tail, *dead, *pooled, *snap;
    int32_t* bpos;
};
}  // namespace

void run_for_shapes(const k::QsaShapes& s, int iters, bool split, int fmt, bool idx_fp8) {
    const bool q4 = fmt == 1;
    const bool nvfp4 = fmt == 2 || fmt == 3;
    const bool rot = fmt == 1 || fmt == 3;
    const bool fp4 = q4 || nvfp4;
    const int NKV = (int) s.n_head_kv, HD = (int) s.head_dim, NH = (int) s.n_head, IQ = (int) s.idx_n_head,
              ID = (int) s.idx_dim, P = (int) s.page_size;
    const int max_cells = 4096, pages = max_cells / P, MT = 8;
    const size_t rows = (size_t) pages * NKV * P;
    const int TS = (int) (s.idx_block - 1) * ID;
    const size_t pooled_bytes = (size_t) (max_cells / 4 + 2) * (size_t) k::qsa_idx_pooled_row_bytes(ID, idx_fp8);
    const k::RopeScaling& sc = k::rope_scaling();
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    for (int i = 5; i < pages; i += 61) table[i] = -1;   // streamed-out pages: host copy only
    int32_t* d_table = dalloc<int32_t>(pages);
    up(d_table, table);
    State st[2]{};
    for (State& x : st) {
        if (fp4) {
            const size_t bytes = rows * (nvfp4 ? k::kv_nvfp4_bytes_per_head(HD) : k::kv_q4_bytes_per_head(HD));
            x.k4 = dalloc<uint8_t>(bytes); x.v4 = dalloc<uint8_t>(bytes);
            x.hk4 = dalloc<uint8_t>(bytes); x.hv4 = dalloc<uint8_t>(bytes);
        } else {
            x.kq = dalloc<int8_t>(rows * HD); x.vq = dalloc<int8_t>(rows * HD);
            x.hkq = dalloc<int8_t>(rows * HD); x.hvq = dalloc<int8_t>(rows * HD);
            x.ks = dalloc<uint16_t>(rows * HD / 64); x.vs = dalloc<uint16_t>(rows * HD / 64);
            x.hks = dalloc<uint16_t>(rows * HD / 64); x.hvs = dalloc<uint16_t>(rows * HD / 64);
        }
        x.tail = dalloc<float>(TS); x.dead = dalloc<float>(ID);
        x.pooled = reinterpret_cast<float*>(dalloc<uint8_t>(pooled_bytes));
        x.snap = dalloc<float>(TS); x.bpos = dalloc<int32_t>(1);
    }
    float *kcur0 = dalloc<float>((size_t) MT * NKV * HD), *kcur[2] = {dalloc<float>((size_t) MT * NKV * HD), dalloc<float>((size_t) MT * NKV * HD)};
    float* vcur = dalloc<float>((size_t) MT * NKV * HD);
    float* vrot = rot ? dalloc<float>((size_t) MT * NKV * HD) : nullptr;
    float* raw = dalloc<float>((size_t) MT * ID);
    float *knorm = dalloc<float>(HD), *iknorm = dalloc<float>(ID), *qnorm = dalloc<float>(HD), *iqnorm = dalloc<float>(ID);
    float* qfull = dalloc<float>((size_t) MT * NH * 2 * HD);
    float *qcur[2] = {dalloc<float>((size_t) MT * NH * HD), dalloc<float>((size_t) MT * NH * HD)};
    float *qidx0 = dalloc<float>((size_t) MT * IQ * ID), *qidx[2] = {dalloc<float>((size_t) MT * IQ * ID), dalloc<float>((size_t) MT * IQ * ID)};
    int32_t* steps = dalloc<int32_t>((size_t) MT * k::kStepCount);
    int32_t* pos = dalloc<int32_t>((size_t) MT * (NH + NKV + IQ));
    auto rnd = [&](float* d, size_t n, float scale, float off = 0.f) {
        std::vector<float> h(n);
        for (auto& x : h) x = nd(rng) * scale + off;
        up(d, h);
    };
    rnd(knorm, HD, 0.2f, 1.f); rnd(iknorm, ID, 0.2f, 1.f); rnd(qnorm, HD, 0.2f, 1.f); rnd(iqnorm, ID, 0.2f, 1.f);
    cudaStream_t cs;
    ck(cudaStreamCreate(&cs), "stream");
    std::vector<float> k_before_rotation, q_before_rotation;
    auto run = [&](int which, int n, bool capture_rotation_input = false) {
        State& x = st[which];
        float* kc = kcur[which];
        const int32_t* pos_q = pos;
        const int32_t* pos_k = pos + MT * NH;
        const int32_t* pos_i = pos + MT * (NH + NKV);
        k::KvHostPools hp;
        if (fp4) { hp.k_q4 = x.hk4; hp.v_q4 = x.hv4; hp.nvfp4 = nvfp4; }
        else { hp.k_q = x.hkq; hp.v_q = x.hvq; hp.k_scale = x.hks; hp.v_scale = x.hvs; }
        if (which == 0) {
            k::native_qsa_rms_norm_weighted(kc, knorm, kc, HD, n * NKV, 1e-6f, cs);
            k::native_rope_apply(kc, kc, n * NKV, HD, 64, sc, pos_k, cs);
            k::copy_from_mapped(x.snap, x.tail, TS, cs);
            const float* v_src = vcur;
            if (rot) {
                if (capture_rotation_input) {
                    ck(cudaStreamSynchronize(cs), "before K rotation");
                    k_before_rotation = down(kc, (size_t) n * NKV * HD);
                }
                k::fwht256_inplace_cuda(kc, n * NKV, cs);
                k::fwht256_cuda(vcur, vrot, n * NKV, cs);
                v_src = vrot;
            }
            if (nvfp4) {
                for (int t = 0; t < n; ++t)
                    k::kv_append_nvfp4_step(x.k4, x.v4, d_table, steps + t * k::kStepCount, kc + t * NKV * HD,
                                            v_src + t * NKV * HD, s, cs, &hp);
            } else if (q4) {
                for (int t = 0; t < n; ++t)
                    k::kv_append_q4_step(x.k4, x.v4, d_table, steps + t * k::kStepCount, kc + t * NKV * HD,
                                         v_src + t * NKV * HD, s, cs, &hp);
            } else {
                for (int t = 0; t < n; ++t)
                    k::kv_append_q8_step(x.kq, x.vq, x.ks, x.vs, d_table, steps + t * k::kStepCount, kc + t * NKV * HD,
                                         v_src + t * NKV * HD, s, cs, &hp);
            }
            const k::QsaIndexerBuffers ib{x.tail, x.dead, x.pooled, x.bpos, idx_fp8};
            for (int t = 0; t < n; ++t)
                k::native_qsa_indexer_append(raw + t * ID, steps + t * k::kStepCount + k::kStepPos, 0, iknorm, 1e-6f, ib,
                                             s, max_cells, sc, cs);
            ck(cudaMemcpy2DAsync(qcur[0], (size_t) HD * 4, qfull, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) (n * NH),
                                 cudaMemcpyDeviceToDevice, cs), "split");
            k::native_qsa_rms_norm_weighted(qcur[0], qnorm, qcur[0], HD, n * NH, 1e-6f, cs);
            k::native_rope_apply(qcur[0], qcur[0], n * NH, HD, 64, sc, pos_q, cs);
            if (rot) {
                if (capture_rotation_input) {
                    ck(cudaStreamSynchronize(cs), "before Q rotation");
                    q_before_rotation = down(qcur[0], (size_t) n * NH * HD);
                }
                k::fwht256_inplace_cuda(qcur[0], n * NH, cs);
            }
            k::native_qsa_rms_norm_weighted(qidx[0], iqnorm, qidx[0], ID, n * IQ, 1e-6f, cs);
            k::native_rope_apply(qidx[0], qidx[0], n * IQ, ID, 64, sc, pos_i, cs);
        } else {
            k::QsaDecKvPost a;
            a.kcur = kc; a.vcur = vcur; a.pos_k = pos_k; a.k_norm = knorm; a.steps = steps;
            a.k_q = x.kq; a.v_q = x.vq; a.k_scale = x.ks; a.v_scale = x.vs; a.page_table = d_table; a.host = hp;
            a.k_q4 = x.k4; a.v_q4 = x.v4;
            a.nvfp4 = nvfp4; a.kv_rot = rot; a.idx_fp8 = idx_fp8;
            a.idx_raw = raw; a.idx_k_norm = iknorm; a.tail = x.tail; a.dead = x.dead; a.pooled = x.pooled;
            a.block_pos = x.bpos; a.tail_snap = x.snap; a.max_cells = max_cells; a.eps = 1e-6f;
            if (split) {
                a.part = 2;
                k::qsa_dec_kv_post(a, n, s, sc, cs);
                a.part = 1;
            }
            k::qsa_dec_kv_post(a, n, s, sc, cs);
            k::QsaDecQPost b;
            b.q_full = qfull; b.qcur = qcur[1]; b.pos_q = pos_q; b.q_norm = qnorm; b.q_idx = qidx[1]; b.pos_i = pos_i;
            b.idx_q_norm = iqnorm; b.eps = 1e-6f; b.rot = rot;
            k::qsa_dec_q_post(b, n, s, sc, cs);
        }
    };
    int64_t p = 0;
    size_t bad_windows = 0;
    int windows = 0;
    std::vector<int> ns = {1, 3, 2, 4, 1, 1, 5, 8, 7, 2, 6, 3, 1, 4, 8, 2, 2, 3};
    for (int rep = 0; rep < 40 && p + 8 < max_cells; ++rep) {
        for (int n : ns) {
            if (p + n >= max_cells) break;
            std::vector<int32_t> hs((size_t) MT * k::kStepCount), hp((size_t) MT * (NH + NKV + IQ));
            for (int t = 0; t < n; ++t) {
                k::qsa_step_fill(hs.data() + t * k::kStepCount, p + t, s);
                for (int h = 0; h < NH; ++h) hp[t * NH + h] = (int32_t) (p + t);
                for (int h = 0; h < NKV; ++h) hp[MT * NH + t * NKV + h] = (int32_t) (p + t);
                for (int h = 0; h < IQ; ++h) hp[MT * (NH + NKV) + t * IQ + h] = (int32_t) (p + t);
            }
            up(steps, hs);
            up(pos, hp);
            rnd(kcur0, (size_t) n * NKV * HD, 1.5f);
            rnd(vcur, (size_t) n * NKV * HD, (rep % 5 == 0) ? 1e-3f : 1.0f);
            rnd(raw, (size_t) n * ID, 2.0f);
            rnd(qfull, (size_t) n * NH * 2 * HD, 1.2f);
            rnd(qidx0, (size_t) n * IQ * ID, 1.2f);
            for (int w = 0; w < 2; ++w) {
                cpy(kcur[w], kcur0, (size_t) n * NKV * HD);
                cpy(qidx[w], qidx0, (size_t) n * IQ * ID);
                run(w, n, rot && p == 0 && w == 0);
            }
            ck(cudaStreamSynchronize(cs), "sync");
            if (fp4) {
                const auto k0 = down(kcur[0], (size_t) n * NKV * HD), k1 = down(kcur[1], k0.size());
                const auto q0 = down(qcur[0], (size_t) n * NH * HD), q1 = down(qcur[1], q0.size());
                bad_windows += ndiff(k0.data(), k1.data(), k0.size()) || ndiff(q0.data(), q1.data(), q0.size());
                if (rot && p == 0) {
                    double max_error = 0.0, max_ref = 0.0;
                    auto compare_cpu = [&](const std::vector<float>& src, const std::vector<float>& gpu) {
                        for (size_t row = 0; row < src.size(); row += HD) {
                            for (unsigned d = 0; d < (unsigned) HD; ++d) {
                                double sum = 0.0;
                                for (unsigned j = 0; j < (unsigned) HD; ++j)
                                    sum += (std::popcount(d & j) & 1 ? -1.0 : 1.0) * src[row + j];
                                const double ref = sum / 16.0;
                                max_ref = std::max(max_ref, std::fabs(ref));
                                max_error = std::max(max_error, std::fabs(ref - gpu[row + d]));
                            }
                        }
                    };
                    compare_cpu(k_before_rotation, k1);
                    compare_cpu(q_before_rotation, q1);
                    const double relative = max_error / std::max(max_ref, 1e-30);
                    std::printf("CPU rotation: max abs %.3g | relative max %.3g\n", max_error, relative);
                    if (relative > 1e-6) ++g_fail;
                }
            }
            ++windows;
            p += n;
        }
    }
    size_t bad = 0;
    auto cmp = [&](const char* what, size_t d) {
        if (d) std::printf("  %s: %zu differ\n", what, d);
        bad += d;
    };
    cmp("windows with different K or Q", bad_windows);
    {
        auto compare_pool = [&](const char* name, const auto* a, const auto* b, size_t count) {
            const auto aa = down(a, count), bb = down(b, count);
            cmp(name, ndiff(aa.data(), bb.data(), count));
        };
        if (fp4) {
            const size_t bytes = rows * (nvfp4 ? k::kv_nvfp4_bytes_per_head(HD) : k::kv_q4_bytes_per_head(HD));
            compare_pool("packed K", st[0].k4, st[1].k4, bytes);
            compare_pool("packed V", st[0].v4, st[1].v4, bytes);
            compare_pool("host packed K", st[0].hk4, st[1].hk4, bytes);
            compare_pool("host packed V", st[0].hv4, st[1].hv4, bytes);
        } else {
            compare_pool("k codes", st[0].kq, st[1].kq, rows * HD);
            compare_pool("v codes", st[0].vq, st[1].vq, rows * HD);
            compare_pool("host k codes", st[0].hkq, st[1].hkq, rows * HD);
            compare_pool("host v codes", st[0].hvq, st[1].hvq, rows * HD);
            compare_pool("k scales", st[0].ks, st[1].ks, rows * HD / 64);
            compare_pool("v scales", st[0].vs, st[1].vs, rows * HD / 64);
            compare_pool("host k scales", st[0].hks, st[1].hks, rows * HD / 64);
            compare_pool("host v scales", st[0].hvs, st[1].hvs, rows * HD / 64);
        }
        const auto ap = down(reinterpret_cast<const uint8_t*>(st[0].pooled), pooled_bytes);
        const auto bp = down(reinterpret_cast<const uint8_t*>(st[1].pooled), pooled_bytes);
        cmp("pooled", ndiff(ap.data(), bp.data(), ap.size()));
        auto af = down(st[0].tail, TS), bf = down(st[1].tail, TS);
        cmp("tail", ndiff(af.data(), bf.data(), af.size()));
        af = down(st[0].snap, TS); bf = down(st[1].snap, TS);
        cmp("tail snapshot", ndiff(af.data(), bf.data(), af.size()));
        af = down(st[0].dead, ID); bf = down(st[1].dead, ID);
        cmp("dead", ndiff(af.data(), bf.data(), af.size()));
        auto ai = down(st[0].bpos, 1), bi = down(st[1].bpos, 1);
        cmp("block_pos", ndiff(ai.data(), bi.data(), 1));
        af = down(kcur[0], (size_t) MT * NKV * HD); bf = down(kcur[1], (size_t) MT * NKV * HD);
        cmp("kcur (last window)", ndiff(af.data(), bf.data(), af.size()));
        af = down(qcur[0], (size_t) MT * NH * HD); bf = down(qcur[1], (size_t) MT * NH * HD);
        cmp("qcur (last window)", ndiff(af.data(), bf.data(), af.size()));
        af = down(qidx[0], (size_t) MT * IQ * ID); bf = down(qidx[1], (size_t) MT * IQ * ID);
        cmp("q_idx (last window)", ndiff(af.data(), bf.data(), af.size()));
    }
    if (bad) ++g_fail;
    const char* label = fmt == 3 ? "NVFP4(rot)" : fmt == 2 ? "NVFP4" : fmt == 1 ? "Q4_0" : "int8";
    std::printf("[G=%lld] %s (idx_fp8=%d, split=%d): %d windows, %lld cells: %s\n",
                (long long) (NH / NKV), label, (int) idx_fp8, (int) split,
                windows, (long long) p, bad ? "FAIL" : "bitwise");
    for (int n : {1, 2, 3, 4, 8}) {
        float ms[2] = {0, 0};
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int w = 0; w < 2; ++w) {
            for (int rep = 0; rep < 2; ++rep) {
                cudaEventRecord(e0, cs);
                for (int it = 0; it < iters; ++it) run(w, n);
                cudaEventRecord(e1, cs);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms[w], e0, e1);
            }
        }
        const size_t row_bytes = NKV * HD * 4 * 3 + ID * 4 + NH * HD * 4 * 2 + IQ * ID * 4 * 2;
        const size_t pool_bytes = fp4 ? 4 * NKV * k::kv_q4_bytes_per_head(HD)
                                      : 4 * NKV * (HD + HD / k::KV_Q8_GROUP * sizeof(uint16_t));
        const double bytes = (double) n * (row_bytes + pool_bytes);
        std::printf("n %d: separate kernels %7.2f us | fused %6.2f us (%.1f GB/s) | %.2fx\n", n, 1e3 * ms[0] / iters,
                    1e3 * ms[1] / iters, bytes / (1e6 * ms[1] / iters), ms[0] / ms[1]);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    cudaStreamDestroy(cs);
    cudaFree(d_table);
    for (State& x : st) {
        cudaFree(x.kq); cudaFree(x.vq); cudaFree(x.hkq); cudaFree(x.hvq);
        cudaFree(x.k4); cudaFree(x.v4); cudaFree(x.hk4); cudaFree(x.hv4);
        cudaFree(x.ks); cudaFree(x.vs); cudaFree(x.hks); cudaFree(x.hvs);
        cudaFree(x.tail); cudaFree(x.dead); cudaFree(x.pooled); cudaFree(x.snap); cudaFree(x.bpos);
    }
    cudaFree(kcur0); cudaFree(kcur[0]); cudaFree(kcur[1]); cudaFree(vcur); cudaFree(vrot); cudaFree(raw);
    cudaFree(knorm); cudaFree(iknorm); cudaFree(qnorm); cudaFree(iqnorm); cudaFree(qfull);
    cudaFree(qcur[0]); cudaFree(qcur[1]); cudaFree(qidx0); cudaFree(qidx[0]); cudaFree(qidx[1]);
    cudaFree(steps); cudaFree(pos);
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    const bool split = argc > 2 && std::atoi(argv[2]) != 0;
    const int fmt = argc > 3 ? std::atoi(argv[3]) : 0;   // 0=int8, 1=q4_0, 2=nvfp4, 3=nvfp4_rot
    const bool idx_fp8 = argc > 4 && std::atoi(argv[4]) != 0;
    run_for_shapes(k::qsa_qwen4_35b_shapes(), iters, split, fmt, idx_fp8);
    run_for_shapes(k::qsa_real_shapes(), iters, split, fmt, idx_fp8);
    std::printf("%s\n", g_fail ? "qsa_dec_fused_parity: FAIL" : "qsa_dec_fused_parity: OK (bitwise, G=8 & G=12)");
    return g_fail ? 1 : 0;
}
