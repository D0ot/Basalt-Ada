// tests/models/qwen4exp/kernels/qsa_scores_parity.cpp - the decode indexer (block scores, then the cluster top-k):
// checks both FP32 and FP8 E4M3 (`QsaIdxFp8Row`, 144 B/row) pooled block keys bitwise against the per-block reference
// kernel and within double-precision / Tensor-Core error of a CPU reference, across single-sequence, segment, and
// Tensor-Core prompt scoring entry points.
//   qsa_scores_parity [iters]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_idx_fp8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
const k::QsaShapes S_ = k::qsa_real_shapes();
const int IQ = (int) S_.idx_n_head, ID = (int) S_.idx_dim, R = (int) S_.idx_block;
int g_fail = 0;
const int64_t MAXB = 32769;   // 131,076 cells

double round_bf16_f64(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0.0;
    const uint32_t b = (u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U;
    float out = 0.0f;
    std::memcpy(&out, &b, sizeof(out));
    return (double) out;
}

double time_us(cudaStream_t st, int iters, char* flush, size_t flush_n, const std::function<void()>& call) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    double tot = 0;
    for (int it = 0; it < iters; ++it) {
        if (flush) ck(cudaMemsetAsync(flush, it, flush_n, st), "flush");
        cudaEventRecord(e0, st);
        call();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        tot += ms;
    }
    return tot / iters * 1000.0;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled((size_t) MAXB * ID), dead(ID);
    for (size_t i = 0; i < pooled.size(); ++i) {
        // Mix IMRoPE dims [0..63] with higher-scale gamma dims [64..127]
        pooled[i] = nd(rng) * ((i % ID) >= 64 ? 3.5f : 1.0f);
    }
    for (int d = 0; d < ID; ++d) dead[d] = nd(rng) * (d >= 64 ? 3.5f : 1.0f);
    float *d_pooled = dalloc<float>(pooled.size()), *d_dead = dalloc<float>(dead.size());
    up(d_pooled, pooled);
    up(d_dead, dead);
    float* d_q = dalloc<float>((size_t) 16 * IQ * ID);
    int32_t* d_steps = dalloc<int32_t>(16 * k::kStepCount);
    float *d_a = dalloc<float>((size_t) 16 * MAXB), *d_b = dalloc<float>((size_t) 16 * MAXB);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    struct Case { const char* label; int nq; std::vector<int> nbid; std::vector<int> nkv; };
    const std::vector<Case> cases = {
        {"1 row, 12.5k blocks, tail", 1, {12500}, {50003}},
        {"3 rows, tail and none", 3, {12500, 12501, 12501}, {50003, 50004, 50006}},
        {"8 rows, mixed lengths", 8, {16000, 100, 31, 32, 33, 8000, 12500, 1}, {64001, 401, 126, 129, 134, 32002, 50000, 4}},
        {"2 rows, n_bid 0 and 1", 2, {0, 1}, {1, 5}},
        {"5 rows, 63..65 blocks", 5, {63, 64, 65, 95, 96}, {253, 257, 261, 383, 386}},
        {"5 rows at 131K", 5, {32763, 32764, 32764, 32765, 32766}, {131055, 131057, 131058, 131063, 131066}},
        {"6 rows at 131K, tails", 6, {32760, 32761, 32762, 32763, 32764, 32765}, {131040, 131045, 131050, 131053, 131059, 131063}},
        {"7 rows at 131K and short", 7, {32766, 32766, 1000, 32767, 0, 32767, 32768}, {131064, 131065, 4001, 131068, 2, 131071, 131072}},
        {"8 rows at 131K", 8, {32761, 32762, 32763, 32764, 32765, 32766, 32767, 32768}, {131044, 131049, 131053, 131058, 131061, 131066, 131070, 131072}},
    };
    for (const Case& c : cases) {
        std::vector<float> q((size_t) c.nq * IQ * ID);
        for (auto& x : q) x = nd(rng);
        std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
        for (int i = 0; i < c.nq; ++i) {
            steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
            steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
            steps[i * k::kStepCount + k::kStepWidth] = 1;
        }
        up(d_q, q);
        up(d_steps, steps);
        const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
        ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
        ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_a, st, -1, true);
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_b, st, active, false);
        ck(cudaStreamSynchronize(st), "sync");
        const auto got = down(d_a, (size_t) c.nq * MAXB), ref = down(d_b, (size_t) c.nq * MAXB);
        const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
        double max_abs = 0, max_rel = 0;
        for (int i = 0; i < c.nq; ++i)
            for (int b = 0; b <= c.nbid[i]; ++b) {
                const float* key = b == c.nbid[i] ? dead.data() : pooled.data() + (size_t) b * ID;
                double sc = 0;
                for (int h = 0; h < IQ; ++h) {
                    double d = 0;
                    for (int j = 0; j < ID; ++j) d += (double) key[j] * q[((size_t) i * IQ + h) * ID + j];
                    sc += d > 0 ? d : 0;
                }
                if (b == c.nbid[i] && c.nkv[i] % R != 0) sc += 1e9;
                const double g = got[(size_t) i * MAXB + b];
                max_abs = std::max(max_abs, std::fabs(g - sc));
                max_rel = std::max(max_rel, std::fabs(g - sc) / std::max(1.0, std::fabs(sc)));
            }
        const bool ok = same && max_rel < 1e-5;
        g_fail += !ok;
        std::printf("%-30s decode vs reference: %s; vs CPU double: max |d| %.3g, max rel %.3g  %s\n", c.label,
                    same ? "bitwise" : "DIFFERS", max_abs, max_rel, ok ? "ok" : "FAIL");
    }

    // ---- Single-pass BF16 MMA prompt block scorer (`qsa_block_scores_bf16`) parity & FP8 guard check
    if (k::qsa_block_scores_bf16_ready(S_)) {
        const bool fp8_refused = !k::qsa_block_scores_bf16(d_pooled, d_dead, d_q, d_steps, 1, MAXB, S_, d_a, st, 64, true);
        g_fail += !fp8_refused;
        std::printf("%-30s BF16 MMA idx_fp8=true fallback guard: %s\n", "qsa_block_scores_bf16",
                    fp8_refused ? "refused ok" : "FAIL");
        std::vector<double> pooled_bf16(pooled.size());
        for (size_t idx = 0; idx < pooled.size(); ++idx) pooled_bf16[idx] = round_bf16_f64(pooled[idx]);
        for (const Case& c : cases) {
            std::vector<float> q((size_t) c.nq * IQ * ID);
            for (auto& x : q) x = nd(rng);
            std::vector<double> q_bf16(q.size());
            for (size_t idx = 0; idx < q.size(); ++idx) q_bf16[idx] = round_bf16_f64(q[idx]);
            std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
            for (int i = 0; i < c.nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = 1;
            }
            up(d_q, q);
            up(d_steps, steps);
            const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
            ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
            const bool ran = k::qsa_block_scores_bf16(d_pooled, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_a, st, active, false);
            k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_b, st, active, false, false);
            ck(cudaStreamSynchronize(st), "sync bf16");
            const auto got = down(d_a, (size_t) c.nq * MAXB), ref = down(d_b, (size_t) c.nq * MAXB);
            double max_bf16_rel = 0.0, err2_fp32 = 0.0, ref2_fp32 = 0.0;
            bool tail_exact = ran, finite_ok = ran;
            for (int i = 0; ran && i < c.nq; ++i) {
                for (int b = 0; b <= c.nbid[i]; ++b) {
                    const float gv = got[(size_t) i * MAXB + b], rv = ref[(size_t) i * MAXB + b];
                    if (!std::isfinite(gv)) { finite_ok = false; break; }
                    if (b == c.nbid[i]) {
                        tail_exact = tail_exact && (gv == rv);
                    } else {
                        const double* kb = pooled_bf16.data() + (size_t) b * ID;
                        double bf_sc = 0.0;
                        for (int h = 0; h < IQ; ++h) {
                            const double* qb = q_bf16.data() + ((size_t) i * IQ + h) * ID;
                            double d = 0.0;
                            for (int j = 0; j < ID; ++j) d += kb[j] * qb[j];
                            if (d > 0.0) bf_sc += d;
                        }
                        max_bf16_rel = std::max(max_bf16_rel, std::fabs((double) gv - bf_sc) / std::max(1.0, std::fabs(bf_sc)));
                        const double df = (double) gv - (double) rv;
                        err2_fp32 += df * df;
                        ref2_fp32 += (double) rv * (double) rv;
                    }
                }
            }
            const double fp32_rms_rel = ref2_fp32 > 0.0 ? std::sqrt(err2_fp32 / ref2_fp32) : 0.0;
            const bool ok = ran && finite_ok && tail_exact && max_bf16_rel < 1.0e-4 && fp32_rms_rel < 5.0e-3;
            g_fail += !ok;
            std::printf("[BF16] %-23s tail=%s, vs BF16-double rel %.3g, vs FP32 RMS rel %.3g  %s\n", c.label,
                        tail_exact ? "bitwise" : "DIFFERS", max_bf16_rel, fp32_rms_rel, ok ? "ok" : "FAIL");
        }
    }

    // ---- FP8 E4M3 (`QsaIdxFp8Row`, 144 B/row) pooled block keys parity across decode, reference, segment, and TC
    {
        std::vector<k::QsaIdxFp8Row> pooled_fp8((size_t) MAXB);
        std::vector<float> pooled_deq((size_t) MAXB * ID);
        for (int64_t b = 0; b < MAXB; ++b) {
            k::host_qsa_idx_fp8_encode(pooled.data() + (size_t) b * ID, pooled_fp8[(size_t) b]);
            k::host_qsa_idx_fp8_decode(pooled_fp8[(size_t) b], pooled_deq.data() + (size_t) b * ID);
        }
        k::QsaIdxFp8Row* d_pooled_fp8 = dalloc<k::QsaIdxFp8Row>(pooled_fp8.size());
        up(d_pooled_fp8, pooled_fp8);

        // Verify device `qsa_idx_fp8_encode_row` matches `host_qsa_idx_fp8_encode` bitwise
        k::QsaIdxFp8Row* d_dead_fp8 = dalloc<k::QsaIdxFp8Row>(1);
        k::qsa_idx_fp8_encode_row(d_dead, d_dead_fp8, st);
        ck(cudaStreamSynchronize(st), "encode_row");
        const auto got_dead_fp8 = down(d_dead_fp8, 1);
        k::QsaIdxFp8Row want_dead_fp8{};
        k::host_qsa_idx_fp8_encode(dead.data(), want_dead_fp8);
        const bool enc_ok = std::memcmp(&got_dead_fp8[0], &want_dead_fp8, sizeof(want_dead_fp8)) == 0;
        g_fail += !enc_ok;
        std::printf("%-30s device encode_row vs host IEEE E4M3: %s\n", "QsaIdxFp8Row encode", enc_ok ? "bitwise ok" : "FAIL");

        float* d_tc = dalloc<float>((size_t) 16 * MAXB);
        for (const Case& c : cases) {
            std::vector<float> q((size_t) c.nq * IQ * ID);
            for (auto& x : q) x = nd(rng);
            std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
            for (int i = 0; i < c.nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = 1;
            }
            up(d_q, q);
            up(d_steps, steps);
            const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
            ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_tc, 0, (size_t) c.nq * MAXB * 4), "z");
            k::qsa_block_scores(reinterpret_cast<const float*>(d_pooled_fp8), d_dead, d_q, d_steps, c.nq, MAXB, S_,
                                d_a, st, -1, true, true);
            k::qsa_block_scores(reinterpret_cast<const float*>(d_pooled_fp8), d_dead, d_q, d_steps, c.nq, MAXB, S_,
                                d_b, st, active, false, true);
            const bool tc_ran = k::qsa_block_scores_tc(reinterpret_cast<const float*>(d_pooled_fp8), d_dead, d_q,
                                                       d_steps, c.nq, MAXB, S_, d_tc, st, active, true);
            ck(cudaStreamSynchronize(st), "sync fp8");
            const auto got = down(d_a, (size_t) c.nq * MAXB), ref = down(d_b, (size_t) c.nq * MAXB),
                       gtc = down(d_tc, (size_t) c.nq * MAXB);
            const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
            double max_rel = 0, max_tc_rel = 0;
            for (int i = 0; i < c.nq; ++i)
                for (int b = 0; b <= c.nbid[i]; ++b) {
                    const float* key = b == c.nbid[i] ? dead.data() : pooled_deq.data() + (size_t) b * ID;
                    double sc = 0;
                    for (int h = 0; h < IQ; ++h) {
                        double d = 0;
                        for (int j = 0; j < ID; ++j) d += (double) key[j] * q[((size_t) i * IQ + h) * ID + j];
                        sc += d > 0 ? d : 0;
                    }
                    if (b == c.nbid[i] && c.nkv[i] % R != 0) sc += 1e9;
                    const double g = got[(size_t) i * MAXB + b];
                    max_rel = std::max(max_rel, std::fabs(g - sc) / std::max(1.0, std::fabs(sc)));
                    if (tc_ran) {
                        const double tcv = gtc[(size_t) i * MAXB + b];
                        max_tc_rel = std::max(max_tc_rel, std::fabs(tcv - sc) / std::max(1.0, std::fabs(sc)));
                    }
                }
            const bool ok = same && max_rel < 1e-5 && (!tc_ran || max_tc_rel < 2.5e-3);
            g_fail += !ok;
            std::printf("[FP8] %-24s decode vs ref: %s; CPU rel %.3g; TC rel %.3g  %s\n", c.label,
                        same ? "bitwise" : "DIFFERS", max_rel, max_tc_rel, ok ? "ok" : "FAIL");
        }
        cudaFree(d_tc);
        if (k::qsa_block_scores_fp8_ready(S_)) {
            const bool fp32_refused = !k::qsa_block_scores_fp8(d_pooled, d_dead, d_q, d_steps, 1, MAXB, S_, d_a, st, 64, false);
            g_fail += !fp32_refused;
            std::printf("%-30s FP8 MMA idx_fp8=false fallback guard: %s\n", "qsa_block_scores_fp8",
                        fp32_refused ? "refused ok" : "FAIL");
            float* d_f8 = dalloc<float>((size_t) 16 * MAXB);
            for (const Case& c : cases) {
                std::vector<float> q((size_t) c.nq * IQ * ID);
                for (auto& x : q) x = nd(rng);
                std::vector<float> q_deq(q.size());
                for (int r = 0; r < c.nq * IQ; ++r) {
                    k::QsaIdxFp8Row qrow{};
                    k::host_qsa_idx_fp8_encode(q.data() + (size_t) r * ID, qrow);
                    k::host_qsa_idx_fp8_decode(qrow, q_deq.data() + (size_t) r * ID);
                }
                std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
                for (int i = 0; i < c.nq; ++i) {
                    steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                    steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                    steps[i * k::kStepCount + k::kStepWidth] = 1;
                }
                up(d_q, q);
                up(d_steps, steps);
                const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
                ck(cudaMemset(d_f8, 0, (size_t) c.nq * MAXB * 4), "z");
                ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
                const bool ran = k::qsa_block_scores_fp8(reinterpret_cast<const float*>(d_pooled_fp8), d_dead, d_q,
                                                         d_steps, c.nq, MAXB, S_, d_f8, st, active, true);
                k::qsa_block_scores(reinterpret_cast<const float*>(d_pooled_fp8), d_dead, d_q, d_steps, c.nq, MAXB, S_,
                                    d_b, st, active, false, true);
                ck(cudaStreamSynchronize(st), "sync fp8 mma");
                const auto got = down(d_f8, (size_t) c.nq * MAXB), ref = down(d_b, (size_t) c.nq * MAXB);
                double max_fp8_rel = 0.0, err2_fp32 = 0.0, ref2_fp32 = 0.0;
                bool tail_exact = ran, finite_ok = ran;
                for (int i = 0; ran && i < c.nq; ++i) {
                    for (int b = 0; b <= c.nbid[i]; ++b) {
                        const float gv = got[(size_t) i * MAXB + b], rv = ref[(size_t) i * MAXB + b];
                        if (!std::isfinite(gv)) { finite_ok = false; break; }
                        if (b == c.nbid[i]) {
                            tail_exact = tail_exact && (gv == rv);
                        } else {
                            const float* kb = pooled_deq.data() + (size_t) b * ID;
                            double fp8_sc = 0.0;
                            for (int h = 0; h < IQ; ++h) {
                                const float* qb = q_deq.data() + ((size_t) i * IQ + h) * ID;
                                double d = 0.0;
                                for (int j = 0; j < ID; ++j) d += (double) kb[j] * (double) qb[j];
                                if (d > 0.0) fp8_sc += d;
                            }
                            max_fp8_rel = std::max(max_fp8_rel, std::fabs((double) gv - fp8_sc) / std::max(1.0, std::fabs(fp8_sc)));
                            const double df = (double) gv - (double) rv;
                            err2_fp32 += df * df;
                            ref2_fp32 += (double) rv * (double) rv;
                        }
                    }
                }
                const double fp32_rms_rel = ref2_fp32 > 0.0 ? std::sqrt(err2_fp32 / ref2_fp32) : 0.0;
                const bool ok = ran && finite_ok && tail_exact && max_fp8_rel < 2.0e-4 && fp32_rms_rel < 3.0e-2;
                g_fail += !ok;
                std::printf("[FP8-MMA] %-20s tail=%s, vs FP8-double rel %.3g, vs FP32-Q RMS rel %.3g  %s\n", c.label,
                            tail_exact ? "bitwise" : "DIFFERS", max_fp8_rel, fp32_rms_rel, ok ? "ok" : "FAIL");
            }
            cudaFree(d_f8);
        }
        cudaFree(d_dead_fp8);
        cudaFree(d_pooled_fp8);
    }

    {   // the segment entry: rows on two slots (slot 0 FP8 E4M3, slot 1 FP32) against the reference kernel per slot
        const int nq = 6;
        std::vector<k::QsaIdxFp8Row> p1_fp8((size_t) MAXB);
        for (int64_t b = 0; b < MAXB; ++b) k::host_qsa_idx_fp8_encode(pooled.data() + (size_t) b * ID, p1_fp8[(size_t) b]);
        k::QsaIdxFp8Row* d_p1_fp8 = dalloc<k::QsaIdxFp8Row>(p1_fp8.size());
        up(d_p1_fp8, p1_fp8);
        std::vector<float> pooled2((size_t) MAXB * ID), dead2(ID);
        for (auto& x : pooled2) x = nd(rng);
        for (auto& x : dead2) x = nd(rng);
        float *d_p2 = dalloc<float>(pooled2.size()), *d_dd2 = dalloc<float>(dead2.size());
        up(d_p2, pooled2);
        up(d_dd2, dead2);
        k::QsaSegSlot slots[2]{};
        slots[0].pooled = reinterpret_cast<float*>(d_p1_fp8); slots[0].dead = d_dead; slots[0].idx_fp8 = 1;
        slots[1].pooled = d_p2; slots[1].dead = d_dd2; slots[1].idx_fp8 = 0;
        k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(2);
        ck(cudaMemcpy(d_slots, slots, sizeof slots, cudaMemcpyHostToDevice), "slots");
        std::vector<k::QsaSeg> rows(16);
        for (int i = 0; i < 16; ++i) { rows[i].slot = i < 3 ? 0 : 1; rows[i].first = 0; rows[i].len = 16; }
        k::QsaSeg* d_rows = dalloc<k::QsaSeg>(16);
        up(d_rows, rows);
        k::QsaSegTable tab;
        tab.slots = d_slots; tab.rows = d_rows; tab.segs = d_rows; tab.n_rows = 16; tab.n_seg = 2;
        const int nkv[nq] = {50003, 50004, 50005, 31001, 31002, 31003};
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            steps[i * k::kStepCount + k::kStepNKv] = nkv[i];
            steps[i * k::kStepCount + k::kStepNBid] = nkv[i] / R;
            steps[i * k::kStepCount + k::kStepWidth] = 1;
        }
        std::vector<float> qq((size_t) nq * IQ * ID);
        for (auto& x : qq) x = nd(rng);
        up(d_q, qq);
        up(d_steps, steps);
        ck(cudaMemset(d_a, 0, (size_t) nq * MAXB * 4), "z");
        k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_a, st, true);
        ck(cudaStreamSynchronize(st), "sync");
        const auto got = down(d_a, (size_t) nq * MAXB);
        bool same = true;
        for (int i = 0; i < nq; ++i) {
            ck(cudaMemset(d_b, 0, (size_t) MAXB * 4), "z");
            const auto& sl = slots[rows[i].slot];
            k::qsa_block_scores(sl.pooled, sl.dead, d_q + (size_t) i * IQ * ID,
                                d_steps + i * k::kStepCount, 1, MAXB, S_, d_b, st, nkv[i] / R + 1, false,
                                sl.idx_fp8 != 0);
            ck(cudaStreamSynchronize(st), "sync");
            const auto ref = down(d_b, (size_t) MAXB);
            same = same && std::memcmp(got.data() + (size_t) i * MAXB, ref.data(), (size_t) MAXB * 4) == 0;
        }
        g_fail += !same;
        std::printf("%-30s segment (FP8+FP32) vs ref: %s  %s\n", "6 rows on 2 slots", same ? "bitwise" : "DIFFERS", same ? "ok" : "FAIL");
        cudaFree(d_p1_fp8);
    }

    {   // the cluster top-k against the reference top-k
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_);
        int64_t same_n = 0, total = 0;
        float* d_sc = dalloc<float>((size_t) 16 * MAXB);
        int32_t* d_st = dalloc<int32_t>(16 * k::kStepCount);
        int32_t *d_ids = dalloc<int32_t>((size_t) 16 * cap), *d_ref = dalloc<int32_t>((size_t) 16 * cap);
        for (int64_t ctx : {2100, 2500, 9001, 33000, 50003, 65002})
            for (int nq : {1, 3, 8, 16})
                for (int pat = 0; pat < 3; ++pat) {
                    std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
                    std::vector<float> sc((size_t) nq * MAXB);
                    for (int i = 0; i < nq; ++i) {
                        const int64_t n_kv = ctx - i * 3;
                        steps[i * k::kStepCount + k::kStepNKv] = (int) n_kv;
                        steps[i * k::kStepCount + k::kStepNBid] = (int) (n_kv / R);
                        steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(n_kv, S_);
                        for (int64_t b = 0; b < MAXB; ++b) {
                            float v = std::fabs(nd(rng)) * 40.0f + 3.0f;
                            if (pat == 1) v = std::floor(v * 0.25f) * 4.0f;
                            if (pat == 2) v = 17.0f;
                            sc[(size_t) i * MAXB + b] = v;
                        }
                        if (n_kv % R != 0) sc[(size_t) i * MAXB + n_kv / R] += 1e9f;
                    }
                    up(d_sc, sc);
                    up(d_st, steps);
                    ck(cudaMemset(d_ids, 0xff, (size_t) nq * cap * 4), "m");
                    ck(cudaMemset(d_ref, 0xff, (size_t) nq * cap * 4), "m");
                    k::qsa_block_topk(d_sc, d_st, nq, MAXB, cap, S_, d_ids, st);
                    k::qsa_block_topk_ref(d_sc, d_st, nq, MAXB, cap, S_, d_ref, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    const auto h = down(d_ids, (size_t) nq * cap), r = down(d_ref, (size_t) nq * cap);
                    for (int i = 0; i < nq; ++i) {
                        const int w = steps[i * k::kStepCount + k::kStepWidth];
                        ++total;
                        same_n += std::equal(h.begin() + (size_t) i * cap, h.begin() + (size_t) i * cap + w, r.begin() + (size_t) i * cap);
                    }
                }
        g_fail += same_n != total;
        std::printf("top-k vs reference: identical selections %lld / %lld  %s\n",
                    (long long) same_n, (long long) total, same_n == total ? "ok" : "FAIL");
    }

    {   // microbench: 3 rows at 131K context, FP32 vs FP8 E4M3 keys cold & warm
        const int64_t mb = 131072 / R + 1;
        std::vector<float> kh((size_t) mb * ID);
        std::vector<k::QsaIdxFp8Row> kh8((size_t) mb);
        for (auto& x : kh) x = nd(rng);
        for (int64_t b = 0; b < mb; ++b) k::host_qsa_idx_fp8_encode(kh.data() + (size_t) b * ID, kh8[(size_t) b]);
        float* d_k = dalloc<float>(kh.size());
        k::QsaIdxFp8Row* d_k8 = dalloc<k::QsaIdxFp8Row>(kh8.size());
        up(d_k, kh);
        up(d_k8, kh8);
        float* d_s = dalloc<float>((size_t) 8 * mb);
        std::vector<float> q((size_t) 3 * IQ * ID);
        for (auto& x : q) x = nd(rng);
        up(d_q, q);
        std::vector<int32_t> steps(3 * k::kStepCount, 0);
        for (int i = 0; i < 3; ++i) {
            const int64_t nkv = 131072 - 3 + i;
            steps[i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
            steps[i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
            steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv, S_);
        }
        up(d_steps, steps);
        const size_t flush_n = 256u << 20;
        char* flush = dalloc<char>(flush_n);
        for (int fp8 = 0; fp8 < 2; ++fp8) {
            const double bytes = (double) (131072 / R) * (fp8 ? sizeof(k::QsaIdxFp8Row) : ID * 4);
            for (int cold = 0; cold < 2; ++cold) {
                const double us = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                    k::qsa_block_scores(fp8 ? reinterpret_cast<const float*>(d_k8) : d_k, d_dead, d_q, d_steps, 3, mb,
                                        S_, d_s, st, -1, true, fp8 != 0);
                });
                std::printf("bench scores 3 rows @ 131K (%s, %-4s): %7.2f us/call, keys %.2f MB = %.0f GB/s\n",
                            fp8 ? "FP8 E4M3" : "FP32    ", cold ? "cold" : "warm", us, bytes / 1e6, bytes / us / 1e3);
            }
        }
        if (k::qsa_block_scores_bf16_ready(S_)) {
            constexpr int nq_p = 256;
            const int64_t nb_p = 131072 / R;
            std::vector<float> qp_h((size_t) nq_p * IQ * ID);
            for (auto& x : qp_h) x = nd(rng);
            std::vector<int32_t> st_p((size_t) nq_p * k::kStepCount, 0);
            for (int i = 0; i < nq_p; ++i) {
                const int64_t nkv = 131072 - nq_p + 1 + i;
                st_p[(size_t) i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
                st_p[(size_t) i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
                st_p[(size_t) i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv, S_);
            }
            float* d_qp = dalloc<float>(qp_h.size());
            int32_t* d_stp = dalloc<int32_t>(st_p.size());
            float* d_sp = dalloc<float>((size_t) nq_p * mb);
            up(d_qp, qp_h);
            up(d_stp, st_p);
            const double flops = 2.0 * (double) nq_p * (double) IQ * (double) nb_p * (double) ID;
            for (int cold = 0; cold < 2; ++cold) {
                const double us = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                    k::qsa_block_scores_bf16(d_k, d_dead, d_qp, d_stp, nq_p, mb, S_, d_sp, st, nb_p + 1, false);
                });
                std::printf("bench prompt BF16 MMA 256 rows @ 131K (%-4s): %7.2f us/call (%.2f TFLOPS)\n",
                            cold ? "cold" : "warm", us, flops / (us * 1e-6) / 1e12);
            }
            cudaFree(d_qp); cudaFree(d_stp); cudaFree(d_sp);
        }
        cudaFree(d_k); cudaFree(d_k8); cudaFree(d_s); cudaFree(flush);
    }
    std::printf("qsa_scores_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
