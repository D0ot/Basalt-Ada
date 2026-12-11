// tests/models/qwen4exp/kernels/dec_gdn_parity.cpp - the verify window's GDN block around dec_gdn_rec / dec_gdn_rec_split
// against the per-stage verify kernels, bitwise across both Qwen4-35B-A3B (2048/16/32) and Flash-Next (2560/16/48)
// geometries, T = 1..16 (kBatchVerifyMaxT), and on both Ada (sm_89, split+norm & dec_gdn_gates + dec_gdn_rec_seg_split)
// and Hopper/Blackwell (sm_90+, cluster + split+norm).
//
//     build/dec_gdn_parity [--bench | --bench-only | --bench-all]
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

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

using namespace basalt::kernels;

namespace {

constexpr float EPS = 1e-6f;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct Fmt {
    int type;
    const char* name;
    int block_bytes;
    int scale_at[2];
};
const Fmt FMTS[] = {
    {12, "Q4_K", 144, {0, 2}}, {13, "Q5_K", 176, {0, 2}}, {14, "Q6_K", 210, {208, -1}},
    {21, "IQ3_S", 110, {0, -1}}, {23, "IQ4_XS", 136, {0, -1}},
};
const Fmt& fmt(int t) {
    for (const Fmt& f : FMTS)
        if (f.type == t) return f;
    std::printf("no format %d\n", t);
    std::exit(1);
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

size_t mat_bytes(int t, int n_in, int n_out) { return (size_t) n_out * (n_in / 256) * fmt(t).block_bytes; }

void* rand_mat(int t, int n_in, int n_out, std::mt19937& rng) {
    const Fmt& f = fmt(t);
    const size_t nb = (size_t) n_out * (n_in / 256), bytes = nb * f.block_bytes;
    std::vector<uint8_t> w(bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (size_t k = 0; k < nb; ++k)
        for (int at : f.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * f.block_bytes + at], &h, 2);
            }
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes + 64));
    CK(cudaMemcpy(d, w.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    return d;
}

template<typename V>
V* upload(const std::vector<V>& h) {
    V* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(V) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    return d;
}
std::vector<float> randn(size_t n, float sd, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<typename V>
std::vector<V> down(const V* d, size_t n) {
    std::vector<V> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(V), cudaMemcpyDeviceToHost));
    return h;
}

long long cmp_f(const char* what, const float* a, const float* b, size_t n, double& max_abs) {
    std::vector<float> ha = down(a, n), hb = down(b, n);
    long long d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&ha[i], &hb[i], 4) != 0) {
            if (d == 0) std::printf("    %s[%zu]: ref %.9g new %.9g\n", what, i, ha[i], hb[i]);
            ++d;
            const double e = std::fabs((double) ha[i] - hb[i]);
            if (e > max_abs) max_abs = e;
        }
        if (!std::isfinite(ha[i]) || !std::isfinite(hb[i])) { std::printf("    %s[%zu] not finite\n", what, i); ++d; }
    }
    return d;
}
long long cmp_b(const char* what, const void* a, const void* b, size_t n) {
    std::vector<uint8_t> ha = down((const uint8_t*) a, n), hb = down((const uint8_t*) b, n);
    long long d = 0;
    for (size_t i = 0; i < n; ++i) d += ha[i] != hb[i];
    if (d) std::printf("    %s: %lld bytes differ\n", what, d);
    return d;
}

double max_err(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double) a[i] - b[i]) / (1.0 + std::fabs((double) b[i])));
    return m;
}

cudaStream_t g_side = nullptr;
cudaEvent_t g_fork = nullptr, g_join = nullptr;
int g_gdnf = 3;

template<int N, int HK, int HV>
struct GdnSuite {
    static constexpr int S = 128;
    static constexpr int C = 2 * HK * S + HV * S;
    static constexpr int ZV = HV * S;
    static constexpr int kMaxWinT = kBatchVerifyMaxT;   // 16 rows (covers both 8-row single verify and 16-row batch verify)

    struct Layer {
        int tq, tz, to;
        void *wqkv, *wz, *wo;
        float *conv_w, *dt, *ssm_a, *gamma, *state;
        uint16_t *wa, *wb;
        size_t bytes = 0;
    };

    static Layer make_layer(int tq, int tz, int to, std::mt19937& rng) {
        Layer L{};
        L.tq = tq; L.tz = tz; L.to = to;
        L.wqkv = rand_mat(tq, N, C, rng);
        L.wz = rand_mat(tz, N, ZV, rng);
        L.wo = rand_mat(to, ZV, N, rng);
        L.conv_w = upload(randn((size_t) C * 4, 0.5f, rng));
        std::vector<float> dt = randn(HV, 1.f, rng), sa(HV), gm(S);
        for (auto& v : sa) v = -std::exp(randn(1, 1.f, rng)[0]);
        for (auto& v : gm) v = 1.f + randn(1, 0.1f, rng)[0];
        L.dt = upload(dt); L.ssm_a = upload(sa); L.gamma = upload(gm);
        std::vector<float> st = randn((size_t) S * HV * S + (size_t) C * 3, 0.1f, rng);
        L.state = upload(st);
        std::vector<uint16_t> a((size_t) HV * N), b((size_t) HV * N);
        std::normal_distribution<float> nd(0.f, 0.03f);
        for (auto& v : a) v = bf16(nd(rng));
        for (auto& v : b) v = bf16(nd(rng));
        L.wa = upload(a); L.wb = upload(b);
        L.bytes = mat_bytes(tq, N, C) + mat_bytes(tz, N, ZV) + mat_bytes(to, ZV, N) + 2 * a.size() * 2 + (size_t) C * 16 +
                  st.size() * 4;
        return L;
    }

    static void free_layer(Layer& L) {
        for (void* p : {L.wqkv, L.wz, L.wo, (void*) L.conv_w, (void*) L.dt, (void*) L.ssm_a, (void*) L.gamma,
                        (void*) L.state, (void*) L.wa, (void*) L.wb})
            CK(cudaFree(p));
    }

    struct Bufs {
        float *qkv, *z, *h, *gate, *beta, *y, *o_raw, *bo, *st_tmp;
        int32_t* d_eight;
        void* xq;
        void* yq;
    };
    static Bufs make_bufs() {
        Bufs b{};
        CK(cudaMalloc(&b.qkv, sizeof(float) * kMaxWinT * C));
        CK(cudaMalloc(&b.z, sizeof(float) * kMaxWinT * ZV));
        CK(cudaMalloc(&b.h, sizeof(float) * kMaxWinT * C));
        CK(cudaMalloc(&b.gate, sizeof(float) * kMaxWinT * HV));
        CK(cudaMalloc(&b.beta, sizeof(float) * kMaxWinT * HV));
        CK(cudaMalloc(&b.y, sizeof(float) * kMaxWinT * ZV));
        CK(cudaMalloc(&b.o_raw, sizeof(float) * kMaxWinT * ZV));
        CK(cudaMalloc(&b.bo, sizeof(float) * kMaxWinT * N));
        CK(cudaMalloc(&b.st_tmp, sizeof(float) * S * HV * S));
        CK(cudaMalloc(&b.d_eight, sizeof(int32_t)));
        const int32_t eight = kVerifyMaxT;
        CK(cudaMemcpy(b.d_eight, &eight, sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&b.xq, native_q8_1_bytes(std::max(N, ZV), kMaxWinT)));
        CK(cudaMalloc(&b.yq, native_q8_1_bytes(ZV, kMaxWinT)));
        return b;
    }
    static void free_bufs(Bufs& b) {
        for (void* p : {(void*) b.qkv, (void*) b.z, (void*) b.h, (void*) b.gate, (void*) b.beta, (void*) b.y,
                        (void*) b.o_raw, (void*) b.bo, (void*) b.st_tmp, (void*) b.d_eight, b.xq, b.yq})
            CK(cudaFree(p));
    }
    static void clear(Bufs& b, cudaStream_t s) {
        CK(cudaMemsetAsync(b.qkv, 0xff, sizeof(float) * kMaxWinT * C, s));
        CK(cudaMemsetAsync(b.z, 0xff, sizeof(float) * kMaxWinT * ZV, s));
        CK(cudaMemsetAsync(b.h, 0xff, sizeof(float) * kMaxWinT * C, s));
        CK(cudaMemsetAsync(b.gate, 0xff, sizeof(float) * kMaxWinT * HV, s));
        CK(cudaMemsetAsync(b.beta, 0xff, sizeof(float) * kMaxWinT * HV, s));
        CK(cudaMemsetAsync(b.y, 0xff, sizeof(float) * kMaxWinT * ZV, s));
        CK(cudaMemsetAsync(b.o_raw, 0xff, sizeof(float) * kMaxWinT * ZV, s));
        CK(cudaMemsetAsync(b.bo, 0xff, sizeof(float) * kMaxWinT * N, s));
        CK(cudaMemsetAsync(b.yq, 0xff, native_q8_1_bytes(ZV, kMaxWinT), s));
    }

    // Single-window verify reference kernels (gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi) accept up to
    // kVerifyMaxT (8) rows per launch; for T in 9..16 (kBatchVerifyMaxT), chain two <=8 slices via st_tmp so L.state
    // stays untouched and CUDA Graph capture remains allocation-free.
    static void run_ref_conv_ab(const float* conv, const float* qkv, const float* conv_w, const float* x,
                                const uint16_t* wa, const uint16_t* wb, const float* dt, const float* ssm_a,
                                float* h, float* gate, float* beta, int T, cudaStream_t s) {
        for (int t0 = 0; t0 < T; t0 += kVerifyMaxT) {
            const int nt = std::min(kVerifyMaxT, T - t0);
            gdn_conv_l2_multi(conv, qkv, conv_w, h, C, 2 * HK, EPS, nt, s, t0);
            gdn_ab_multi(x + (size_t) t0 * N, wa, wb, dt, ssm_a,
                         gate + (size_t) t0 * HV, beta + (size_t) t0 * HV, N, HV, nt, s);
        }
    }
    static void run_ref_step_norm(float* state, float* st_tmp, const int32_t* d_eight, const float* h,
                                  const float* gate, const float* beta, const float* z, const float* gamma,
                                  float* y, int T, cudaStream_t s) {
        if (T <= kVerifyMaxT) {
            gdn_step_norm_multi(state, h, C, gate, beta, z, gamma, EPS, y, HK, HV, T, nullptr, s, 0);
            return;
        }
        CK(cudaMemcpyAsync(st_tmp, state, (size_t) S * HV * S * sizeof(float), cudaMemcpyDeviceToDevice, s));
        gdn_step_norm_multi(st_tmp, h, C, gate, beta, z, gamma, EPS, y, HK, HV, kVerifyMaxT, d_eight, s, 0);
        gdn_step_norm_multi(st_tmp, h + (size_t) kVerifyMaxT * C, C,
                            gate + (size_t) kVerifyMaxT * HV, beta + (size_t) kVerifyMaxT * HV,
                            z + (size_t) kVerifyMaxT * ZV, gamma, EPS,
                            y + (size_t) kVerifyMaxT * ZV, HK, HV, T - kVerifyMaxT, nullptr, s, 0);
    }

    static void run_ref(const Layer& L, const float* x, Bufs& b, int T, cudaStream_t s, int stages = 7) {
        const float* conv = L.state + (size_t) S * HV * S;
        if (stages & 1) {
            native_quantize_q8_1(x, b.xq, N, T, s);
            native_mmvq(L.tq, L.wqkv, b.xq, b.qkv, N, C, T, s);
        }
        if (stages & 2) {
            run_ref_conv_ab(conv, b.qkv, L.conv_w, x, L.wa, L.wb, L.dt, L.ssm_a, b.h, b.gate, b.beta, T, s);
        }
        if (stages & 1) native_mmvq(L.tz, L.wz, b.xq, b.z, N, ZV, T, s);
        if (stages & 2) {
            run_ref_step_norm(L.state, b.st_tmp, b.d_eight, b.h, b.gate, b.beta, b.z, L.gamma, b.y, T, s);
        }
        if (stages & 4) {
            native_quantize_q8_1(b.y, b.yq, ZV, T, s);
            native_mmvq(L.to, L.wo, b.yq, b.bo, ZV, N, T, s);
        }
    }

    // in_place = true: matches record_gdn.cpp (a.o = b.y, a.y = nullptr).
    // in_place = false: also populates b.y (FP32) from rec_norm_kernel for direct bitwise check vs gdn_step_norm_multi.
    static void run_gdnf(const Layer& L, const float* x, Bufs& b, int T, cudaStream_t s, int stages = 7,
                         bool in_place = true) {
        const bool fork = g_gdnf >= 2 && stages == 7;
        auto z_side = [&] {
            CK(cudaEventRecord(g_fork, s));
            CK(cudaStreamWaitEvent(g_side, g_fork, 0));
            PdlScope pz(true, true);
            native_mmvq(L.tz, L.wz, b.xq, b.z, N, ZV, T, g_side);
            CK(cudaEventRecord(g_join, g_side));
        };
        DecRecArgs a;
        a.state = L.state; a.qkv = b.qkv; a.conv_w = L.conv_w; a.x = x; a.w_alpha = L.wa; a.w_beta = L.wb;
        a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = b.z; a.gamma = L.gamma; a.h = b.h; a.gate = b.gate; a.beta = b.beta;
        a.y = in_place ? nullptr : b.y;
        a.o = in_place ? b.y : b.o_raw;
        a.yq = b.yq; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
        a.early_trigger = true;
        if (stages & 1) {
            native_quantize_q8_1(x, b.xq, N, T, s);
            if (fork && g_gdnf == 3) z_side();
            native_mmvq(L.tq, L.wqkv, b.xq, b.qkv, N, C, T, s);
            if (!fork) native_mmvq(L.tz, L.wz, b.xq, b.z, N, ZV, T, s);
        }
        if (stages & 2) {
            if (g_gdnf == 1) {
                dec_gdn_rec(a, T, s);
            } else {
                if (fork && g_gdnf == 2) z_side();
                dec_gdn_rec_split(a, T, s);
                if (fork) CK(cudaStreamWaitEvent(s, g_join, 0));
                PdlScope pn(true, fork);
                dec_gdn_rec_norm(a, T, s);
            }
        }
        if (stages & 4) native_mmvq(L.to, L.wo, b.yq, b.bo, ZV, N, T, s);
    }

    static bool parity_gdnf(cudaStream_t s, bool has_clusters) {
        bool ok = true;
        const int first_mode = has_clusters ? 1 : 2;
        for (g_gdnf = first_mode; g_gdnf <= 3; ++g_gdnf) {
            std::mt19937 rng(43);
            const int combos[5][3] = {{14, 23, 14}, {23, 21, 13}, {12, 14, 21}, {13, 12, 23}, {14, 13, 12}};
            Bufs r = make_bufs(), n = make_bufs(), ni = make_bufs(), w16 = make_bufs();
            for (const auto& cb : combos) {
                Layer L = make_layer(cb[0], cb[1], cb[2], rng);
                const std::vector<float> st0 = down(L.state, (size_t) S * HV * S + (size_t) C * 3);
                float* x = upload(randn((size_t) kMaxWinT * N, 1.f, rng));
                clear(w16, s);
                run_gdnf(L, x, w16, kMaxWinT, s, 7, false);
                for (int T = 1; T <= kMaxWinT; ++T) {
                    clear(r, s); clear(n, s); clear(ni, s);
                    run_ref(L, x, r, T, s);
                    run_gdnf(L, x, n, T, s, 7, false);
                    run_gdnf(L, x, ni, T, s, 7, true);
                    CK(cudaStreamSynchronize(s));
                    double ma = 0;
                    long long d = 0, inv = 0;
                    d += cmp_f("qkv", r.qkv, n.qkv, (size_t) T * C, ma);
                    d += cmp_f("z", r.z, n.z, (size_t) T * ZV, ma);
                    d += cmp_f("gate", r.gate, n.gate, (size_t) T * HV, ma);
                    d += cmp_f("beta", r.beta, n.beta, (size_t) T * HV, ma);
                    d += cmp_f("h", r.h, n.h, (size_t) T * C, ma);
                    d += cmp_f("y", r.y, n.y, (size_t) T * ZV, ma);
                    d += cmp_b("yq", r.yq, n.yq, native_q8_1_bytes(ZV, T));
                    d += cmp_f("out", r.bo, n.bo, (size_t) T * N, ma);
                    d += cmp_b("yq_inplace", r.yq, ni.yq, native_q8_1_bytes(ZV, T));
                    d += cmp_f("out_inplace", r.bo, ni.bo, (size_t) T * N, ma);
                    inv += cmp_f("h@16", w16.h, n.h, (size_t) T * C, ma);
                    inv += cmp_f("y@16", w16.y, n.y, (size_t) T * ZV, ma);
                    inv += cmp_b("yq@16", w16.yq, n.yq, native_q8_1_bytes(ZV, T));
                    inv += cmp_f("out@16", w16.bo, n.bo, (size_t) T * N, ma);
                    const std::vector<float> st1 = down(L.state, st0.size());
                    const bool st_ok = std::memcmp(st0.data(), st1.data(), st0.size() * 4) == 0;
                    if (d != 0 || inv != 0 || !st_ok || T == 1 || T == 8 || T == 9 || T == 15 || T == 16)
                        std::printf("[N=%d HV=%d] gdnf=%d qkv %-6s z %-6s out %-6s T=%2d: vs ref %s (max abs %.3g), columns vs T=16 %s%s\n",
                                    N, HV, g_gdnf, fmt(cb[0]).name, fmt(cb[1]).name, fmt(cb[2]).name, T,
                                    d == 0 ? "bitwise" : "DIFF", ma, inv == 0 ? "bitwise" : "DIFF",
                                    st_ok ? "" : " STATE WRITTEN");
                    ok = ok && d == 0 && inv == 0 && st_ok;
                }
                // Subnormal / all-zero activation edge check on rec_norm_kernel's Q8_1 path
                {
                    std::vector<float> sub((size_t) 2 * ZV, 0.0f);
                    for (size_t i = 0; i < (size_t) ZV; ++i) {
                        const uint32_t raw = (uint32_t) ((i % 32 == 0) ? 0u : (1u + (i % 1023u)));   // IEEE subnormals
                        std::memcpy(&sub[i], &raw, 4);
                    }
                    float* d_sub = upload(sub);
                    float* d_ones = upload(std::vector<float>(S, 1.0f));
                    float* d_z0 = upload(std::vector<float>((size_t) 2 * ZV, 0.0f));
                    void *yq_ref = nullptr, *yq_new = nullptr;
                    float* y_ref = nullptr;
                    CK(cudaMalloc(&y_ref, (size_t) 2 * ZV * 4));
                    CK(cudaMalloc(&yq_ref, native_q8_1_bytes(ZV, 2)));
                    CK(cudaMalloc(&yq_new, native_q8_1_bytes(ZV, 2)));
                    DecRecArgs na{};
                    na.o = d_sub; na.z = d_z0; na.gamma = d_ones; na.y = y_ref; na.yq = yq_new;
                    na.C = C; na.n_embd = N; na.h_k = HK; na.h_v = HV; na.eps = EPS;
                    dec_gdn_rec_norm(na, 2, s);
                    native_quantize_q8_1(y_ref, yq_ref, ZV, 2, s);
                    CK(cudaStreamSynchronize(s));
                    ok = ok && cmp_b("subnormal_yq", yq_ref, yq_new, native_q8_1_bytes(ZV, 2)) == 0;
                    for (void* p : {(void*) d_sub, (void*) d_ones, (void*) d_z0, (void*) y_ref, yq_ref, yq_new})
                        CK(cudaFree(p));
                }
                CK(cudaFree(x));
                free_layer(L);
            }
            free_bufs(r); free_bufs(n); free_bufs(ni); free_bufs(w16);
        }
        return ok;
    }

    struct CpuSeg {
        std::vector<float> h, y;
    };
    static CpuSeg cpu_seg(const std::vector<float>& st0, const std::vector<float>& qkv, const std::vector<float>& z,
                          const std::vector<float>& cw, const std::vector<float>& gamma, const std::vector<float>& gate,
                          const std::vector<float>& beta, int n) {
        CpuSeg r;
        r.h.assign((size_t) n * C, 0.f);
        r.y.assign((size_t) n * ZV, 0.f);
        const float* hist = st0.data() + (size_t) S * HV * S;
        for (int t = 0; t < n; ++t) {
            for (int c = 0; c < C; ++c) {
                double win[4];
                for (int j = 0; j < 4; ++j) {
                    const int src = t + j;
                    win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
                }
                double sum = 0;
                for (int j = 0; j < 4; ++j) sum += win[j] * cw[(size_t) c * 4 + j];
                r.h[(size_t) t * C + c] = (float) (sum / (1.0 + std::exp(-sum)));
            }
            for (int hd = 0; hd < 2 * HK; ++hd) {
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += (double) r.h[(size_t) t * C + hd * S + i] * r.h[(size_t) t * C + hd * S + i];
                const double sc = 1.0 / std::sqrt(ss + EPS);
                for (int i = 0; i < S; ++i) r.h[(size_t) t * C + hd * S + i] = (float) (r.h[(size_t) t * C + hd * S + i] * sc);
            }
        }
        std::vector<double> sd(st0.begin(), st0.begin() + (size_t) S * HV * S);
        const int qk = S * HK;
        for (int t = 0; t < n; ++t)
            for (int hd = 0; hd < HV; ++hd) {
                const int qh = hd % HK;
                const float* ht = &r.h[(size_t) t * C];
                const double g = std::exp((double) gate[(size_t) t * HV + hd]), b = beta[(size_t) t * HV + hd];
                std::vector<double> oc(S);
                for (int j = 0; j < S; ++j) {
                    double kv = 0;
                    for (int i = 0; i < S; ++i) kv += sd[((size_t) i * HV + hd) * S + j] * ht[qk + qh * S + i];
                    const double delta = (ht[2 * qk + hd * S + j] - g * kv) * b;
                    double o = 0;
                    for (int i = 0; i < S; ++i) {
                        double& v = sd[((size_t) i * HV + hd) * S + j];
                        v = g * v + ht[qk + qh * S + i] * delta;
                        o += v * ht[qh * S + i];
                    }
                    oc[j] = o / std::sqrt((double) S);
                }
                double ss = 0;
                for (int j = 0; j < S; ++j) ss += oc[j] * oc[j];
                const double scale = 1.0 / std::sqrt(ss / S + EPS);
                for (int j = 0; j < S; ++j) {
                    const double zz = z[(size_t) t * ZV + hd * S + j];
                    r.y[(size_t) t * ZV + hd * S + j] = (float) (oc[j] * scale * gamma[j] * (1.0 / (1.0 + std::exp(-zz))));
                }
            }
        return r;
    }

    static std::vector<float> cpu_commit(const std::vector<float>& st0, const float* h, const float* qkv,
                                         const float* gate, const float* beta, int n_keep) {
        std::vector<float> r = st0;
        std::vector<double> sd(st0.begin(), st0.begin() + (size_t) S * HV * S);
        const int qk = S * HK;
        for (int t = 0; t < n_keep; ++t)
            for (int hd = 0; hd < HV; ++hd) {
                const int qh = hd % HK;
                const float* ht = h + (size_t) t * C;
                const double g = std::exp((double) gate[(size_t) t * HV + hd]), b = beta[(size_t) t * HV + hd];
                for (int j = 0; j < S; ++j) {
                    double kv = 0;
                    for (int i = 0; i < S; ++i) kv += sd[((size_t) i * HV + hd) * S + j] * ht[qk + qh * S + i];
                    const double delta = (ht[2 * qk + hd * S + j] - g * kv) * b;
                    for (int i = 0; i < S; ++i) {
                        double& v = sd[((size_t) i * HV + hd) * S + j];
                        v = g * v + ht[qk + qh * S + i] * delta;
                    }
                }
            }
        if (n_keep > 0) {
            for (size_t i = 0; i < sd.size(); ++i) r[i] = (float) sd[i];
            const float* hist = st0.data() + (size_t) S * HV * S;
            for (int c = 0; c < C; ++c)
                for (int j = 0; j < 3; ++j) {
                    const int src = n_keep + j;
                    r[(size_t) S * HV * S + c * 3 + j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
                }
        }
        return r;
    }

    static bool parity_seg(cudaStream_t s, bool has_clusters) {
        std::mt19937 rng(97);
        bool ok = true;
        const size_t SF = (size_t) S * HV * S + (size_t) C * 3;
        Layer L = make_layer(14, 23, 14, rng);
        const std::vector<float> cw = down(L.conv_w, (size_t) C * 4), gam = down(L.gamma, S);
        constexpr int NL = 2;
        const int layer = 1;

        // Build explicit multi-slot segment plans covering dual-slot 8+8=16, uneven 7+9=16, 16x1, 4x8=32 (2*kDecMaxT), and randomized windows
        std::vector<std::vector<int>> plans = {
            {8, 8},
            {7, 9},
            {16},
            {4, 4, 4, 4},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
            {8, 8, 8, 8},
        };
        const int counts[4] = {1, 2, 5, 8};
        for (int trial = 0; trial < 3; ++trial)
            for (int nseg : counts) {
                std::vector<int> T(nseg);
                for (int k = 0; k < nseg; ++k) {
                    T[k] = trial == 0 ? 1 : 1 + (int) (rng() % kVerifyMaxT);
                    if (trial == 2 && k % 2) T[k] = kVerifyMaxT;
                }
                plans.push_back(T);
            }

        for (size_t pi = 0; pi < plans.size(); ++pi) {
            const std::vector<int>& T = plans[pi];
            const int nseg = (int) T.size();
            std::vector<int> keep(nseg), row0(nseg);
            int R = 0, tmax = 1;
            for (int k = 0; k < nseg; ++k) {
                // gdn_commit_layers_seg commits up to kVerifyMaxT (8) rows per segment
                const int max_keep = std::min(T[k], kVerifyMaxT);
                keep[k] = (pi < 6) ? max_keep : (int) (rng() % (max_keep + 1));
                row0[k] = R;
                R += T[k];
                tmax = std::max(tmax, T[k]);
            }
            std::vector<float*> sbase(nseg);
            std::vector<std::vector<float>> st0(nseg);
            for (int k = 0; k < nseg; ++k) {
                st0[k] = randn(NL * SF, 0.1f, rng);
                sbase[k] = upload(st0[k]);
            }
            const std::vector<float> qkv = randn((size_t) R * C, 1.f, rng), z = randn((size_t) R * ZV, 1.f, rng),
                                     x = randn((size_t) R * N, 1.f, rng);
            float *d_qkv = upload(qkv), *d_z = upload(z), *d_x = upload(x);
            std::vector<SegRow> rows(R);
            for (int k = 0; k < nseg; ++k)
                for (int j = 0; j < T[k]; ++j)
                    rows[row0[k] + j] = SegRow{sbase[k], row0[k], j, T[k], keep[k], k, 100 + j};
            SegRow* d_rows = upload(rows);
            auto fbuf = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4 + 64)); CK(cudaMemset(p, 0xff, n * 4)); return p; };
            float *h_r = fbuf((size_t) R * C), *g_r = fbuf((size_t) R * HV), *b_r = fbuf((size_t) R * HV),
                  *y_r = fbuf((size_t) R * ZV);
            float *h_f1 = fbuf((size_t) R * C), *g_f1 = fbuf((size_t) R * HV), *b_f1 = fbuf((size_t) R * HV),
                  *y_f1 = fbuf((size_t) R * ZV), *o_f1 = fbuf((size_t) R * ZV);
            void *yq_r, *yq_f, *yq_ss1, *yq_ss2;
            const size_t yq_bytes = (size_t) R * (ZV / 32) * 36;
            CK(cudaMalloc(&yq_r, yq_bytes + 64)); CK(cudaMemset(yq_r, 0xff, yq_bytes));
            CK(cudaMalloc(&yq_f, yq_bytes + 64)); CK(cudaMemset(yq_f, 0xff, yq_bytes));
            CK(cudaMalloc(&yq_ss1, yq_bytes + 64)); CK(cudaMemset(yq_ss1, 0xff, yq_bytes));
            CK(cudaMalloc(&yq_ss2, yq_bytes + 64)); CK(cudaMemset(yq_ss2, 0xff, yq_bytes));
            float* st_tmp = fbuf((size_t) S * HV * S);
            int32_t* d_eight = nullptr;
            CK(cudaMalloc(&d_eight, sizeof(int32_t)));
            const int32_t eight_val = kVerifyMaxT;
            CK(cudaMemcpy(d_eight, &eight_val, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            for (int k = 0; k < nseg; ++k) {
                const size_t r0 = row0[k];
                float* st = sbase[k] + layer * SF;
                run_ref_conv_ab(st + (size_t) S * HV * S, d_qkv + r0 * C, L.conv_w, d_x + r0 * N,
                                L.wa, L.wb, L.dt, L.ssm_a, h_r + r0 * C, g_r + r0 * HV, b_r + r0 * HV, T[k], s);
                run_ref_step_norm(st, st_tmp, d_eight, h_r + r0 * C, g_r + r0 * HV, b_r + r0 * HV,
                                  d_z + r0 * ZV, L.gamma, y_r + r0 * ZV, T[k], s);
                DecRecArgs a;
                a.state = st; a.qkv = d_qkv + r0 * C; a.conv_w = L.conv_w; a.x = d_x + r0 * N; a.w_alpha = L.wa;
                a.w_beta = L.wb; a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = d_z + r0 * ZV; a.gamma = L.gamma;
                a.h = h_f1 + r0 * C; a.gate = g_f1 + r0 * HV; a.beta = b_f1 + r0 * HV; a.y = y_f1 + r0 * ZV;
                a.o = o_f1 + r0 * ZV;
                a.yq = (char*) yq_r + r0 * (ZV / 32) * 36; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
                if (has_clusters) {
                    dec_gdn_rec(a, T[k], s);
                } else {
                    dec_gdn_rec_split(a, T[k], s);
                    dec_gdn_rec_norm(a, T[k], s);
                }
            }
            float *h_s = fbuf((size_t) R * C), *y_s = fbuf((size_t) R * ZV);
            float *h_f = fbuf((size_t) R * C), *g_f = fbuf((size_t) R * HV), *b_f = fbuf((size_t) R * HV),
                  *y_f = fbuf((size_t) R * ZV);
            // Ada sm_89 production segmented verify path: dec_gdn_gates + dec_gdn_rec_seg_split (both run_norm=true and false+norm)
            float *d_gates = fbuf((size_t) 2 * R * HV);
            float *h_ss1 = fbuf((size_t) R * C), *g_ss1 = fbuf((size_t) R * HV), *b_ss1 = fbuf((size_t) R * HV),
                  *y_ss1 = fbuf((size_t) R * ZV), *o_ss1 = fbuf((size_t) R * ZV);
            float *h_ss2 = fbuf((size_t) R * C), *g_ss2 = fbuf((size_t) R * HV), *b_ss2 = fbuf((size_t) R * HV),
                  *y_ss2 = fbuf((size_t) R * ZV), *o_ss2 = fbuf((size_t) R * ZV);
            CK(cudaDeviceSynchronize());
            // dec_gdn_gates and dec_gdn_rec_seg_split accept up to 2 * kDecMaxT (32) total rows across segments
            const bool test_seg_split = (R <= 2 * kDecMaxT);
            gdn_conv_l2_seg(d_rows, layer * SF + (size_t) S * HV * S, d_qkv, L.conv_w, h_s, C, 2 * HK, EPS, R, s);
            gdn_step_norm_seg(d_rows, layer * SF, h_r, C, g_r, b_r, d_z, L.gamma, EPS, y_s, HK, HV, R, s);
            if (test_seg_split) {
                DecRecArgs a1{};
                a1.qkv = d_qkv; a1.conv_w = L.conv_w; a1.x = d_x; a1.w_alpha = L.wa; a1.w_beta = L.wb;
                a1.dt = L.dt; a1.ssm_a = L.ssm_a; a1.z = d_z; a1.gamma = L.gamma;
                a1.h = h_ss1; a1.gate = g_ss1; a1.beta = b_ss1; a1.y = y_ss1; a1.o = o_ss1; a1.yq = yq_ss1;
                a1.C = C; a1.n_embd = N; a1.h_k = HK; a1.h_v = HV; a1.eps = EPS;
                dec_gdn_gates(a1, R, d_gates, s);
                dec_gdn_rec_seg_split(a1, d_rows, layer * SF, R, tmax, R, s, nullptr, 0, 0, d_gates, true);

                DecRecArgs a2 = a1;
                a2.h = h_ss2; a2.gate = g_ss2; a2.beta = b_ss2; a2.y = y_ss2; a2.o = o_ss2; a2.yq = yq_ss2;
                dec_gdn_rec_seg_split(a2, d_rows, layer * SF, R, tmax, R, s, nullptr, 0, 0, d_gates, false);
                dec_gdn_rec_norm(a2, R, s);
            }
            if (has_clusters) {
                DecRecArgs a;
                a.qkv = d_qkv; a.conv_w = L.conv_w; a.x = d_x; a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt;
                a.ssm_a = L.ssm_a; a.z = d_z; a.gamma = L.gamma; a.h = h_f; a.gate = g_f; a.beta = b_f; a.y = y_f;
                a.yq = yq_f; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
                dec_gdn_rec_seg(a, d_rows, layer * SF, R, tmax, s);
            }
            CK(cudaStreamSynchronize(s));
            long long d = 0;
            double ma = 0;
            d += cmp_f("conv seg", h_r, h_s, (size_t) R * C, ma);
            d += cmp_f("step_norm seg", y_r, y_s, (size_t) R * ZV, ma);
            d += cmp_f("per-seg split h", h_r, h_f1, (size_t) R * C, ma);
            d += cmp_f("per-seg split gate", g_r, g_f1, (size_t) R * HV, ma);
            d += cmp_f("per-seg split beta", b_r, b_f1, (size_t) R * HV, ma);
            d += cmp_f("per-seg split y", y_r, y_f1, (size_t) R * ZV, ma);
            if (test_seg_split) {
                // Verify Ada sm_89 dec_gdn_gates + dec_gdn_rec_seg_split (run_norm=true and run_norm=false + dec_gdn_rec_norm)
                d += cmp_f("dec_gdn_gates alpha", g_f1, d_gates, (size_t) R * HV, ma);
                d += cmp_f("dec_gdn_gates beta", b_f1, d_gates + (size_t) R * HV, (size_t) R * HV, ma);
                d += cmp_f("seg_split(norm=1) h", h_f1, h_ss1, (size_t) R * C, ma);
                d += cmp_f("seg_split(norm=1) gate", g_f1, g_ss1, (size_t) R * HV, ma);
                d += cmp_f("seg_split(norm=1) beta", b_f1, b_ss1, (size_t) R * HV, ma);
                d += cmp_f("seg_split(norm=1) y", y_f1, y_ss1, (size_t) R * ZV, ma);
                d += cmp_b("seg_split(norm=1) yq", yq_r, yq_ss1, yq_bytes);
                d += cmp_f("seg_split(norm=0)+norm h", h_f1, h_ss2, (size_t) R * C, ma);
                d += cmp_f("seg_split(norm=0)+norm y", y_f1, y_ss2, (size_t) R * ZV, ma);
                d += cmp_b("seg_split(norm=0)+norm yq", yq_r, yq_ss2, yq_bytes);
            }
            if (has_clusters) {
                d += cmp_f("rec seg h", h_f1, h_f, (size_t) R * C, ma);
                d += cmp_f("rec seg gate", g_f1, g_f, (size_t) R * HV, ma);
                d += cmp_f("rec seg beta", b_f1, b_f, (size_t) R * HV, ma);
                d += cmp_f("rec seg y", y_f1, y_f, (size_t) R * ZV, ma);
                d += cmp_b("rec seg yq", yq_r, yq_f, yq_bytes);
            }
            double ec = 0, ey = 0;
            const float* g_chk = test_seg_split ? g_ss1 : g_f1;
            const float* b_chk = test_seg_split ? b_ss1 : b_f1;
            const float* h_chk = test_seg_split ? h_ss1 : h_f1;
            const float* y_chk = test_seg_split ? y_ss1 : y_f1;
            for (int k = 0; k < nseg; ++k) {
                const size_t r0 = row0[k];
                const std::vector<float> sl(st0[k].begin() + layer * SF, st0[k].begin() + (layer + 1) * SF);
                const CpuSeg c = cpu_seg(sl, std::vector<float>(qkv.begin() + r0 * C, qkv.begin() + (r0 + T[k]) * C),
                                         std::vector<float>(z.begin() + r0 * ZV, z.begin() + (r0 + T[k]) * ZV), cw, gam,
                                         down(g_chk + r0 * HV, (size_t) T[k] * HV), down(b_chk + r0 * HV, (size_t) T[k] * HV),
                                         T[k]);
                const std::vector<float> hs = down(h_chk + r0 * C, (size_t) T[k] * C), ys = down(y_chk + r0 * ZV, (size_t) T[k] * ZV);
                ec = std::max(ec, max_err(hs.data(), c.h.data(), c.h.size()));
                ey = std::max(ey, max_err(ys.data(), c.y.data(), c.y.size()));
            }
            const int CNL = 2;
            const std::vector<float> hL = randn((size_t) CNL * R * C, 0.1f, rng), qL = randn((size_t) CNL * R * C, 1.f, rng),
                                     gL = randn((size_t) CNL * R * HV, 0.3f, rng), bL = randn((size_t) CNL * R * HV, 0.3f, rng);
            float *d_hL = upload(hL), *d_qL = upload(qL), *d_gL = upload(gL), *d_bL = upload(bL);
            std::vector<float*> sref(nseg);
            for (int k = 0; k < nseg; ++k) sref[k] = upload(st0[k]);
            for (int k = 0; k < nseg; ++k) CK(cudaMemcpy(sbase[k], st0[k].data(), NL * SF * 4, cudaMemcpyHostToDevice));
            std::vector<int32_t*> nks(nseg);
            for (int k = 0; k < nseg; ++k) {
                CK(cudaMalloc(&nks[k], 4));
                CK(cudaMemcpy(nks[k], &keep[k], 4, cudaMemcpyHostToDevice));
                CK(cudaDeviceSynchronize());
                GdnCommitLayers a;
                a.state = sref[k]; a.h = d_hL + (size_t) row0[k] * C; a.qkv = d_qL + (size_t) row0[k] * C;
                a.gate = d_gL + (size_t) row0[k] * HV; a.beta = d_bL + (size_t) row0[k] * HV;
                a.state_stride = SF; a.h_stride = (size_t) R * C; a.gb_stride = (size_t) R * HV;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = CNL; a.n_keep = nks[k];
                gdn_commit_layers(a, s, 32);
            }
            {
                GdnCommitSeg a;
                a.rows = d_rows; a.state_off = 0; a.state_stride = SF; a.h_stride = (size_t) R * C;
                a.gb_stride = (size_t) R * HV; a.h = d_hL; a.qkv = d_qL; a.gate = d_gL; a.beta = d_bL;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = CNL; a.n_rows = R;
                gdn_commit_layers_seg(a, s, 32);
            }
            CK(cudaStreamSynchronize(s));
            double es = 0;
            for (int k = 0; k < nseg; ++k) {
                d += cmp_f("commit seg", sref[k], sbase[k], NL * SF, ma);
                for (int l = 0; l < CNL; ++l) {
                    const std::vector<float> sl(st0[k].begin() + l * SF, st0[k].begin() + (l + 1) * SF);
                    const size_t r0 = row0[k], lr = (size_t) l * R;
                    const std::vector<float> c = cpu_commit(sl, hL.data() + (lr + r0) * C, qL.data() + (lr + r0) * C,
                                                            gL.data() + (lr + r0) * HV, bL.data() + (lr + r0) * HV, keep[k]);
                    const std::vector<float> got = down(sbase[k] + l * SF, SF);
                    es = std::max(es, max_err(got.data(), c.data(), SF));
                }
                CK(cudaFree(nks[k]));
            }
            std::printf("[N=%d HV=%d] seg S=%2d R=%2d T={", N, HV, nseg, R);
            for (int k = 0; k < nseg; ++k) std::printf("%d%s", T[k], k + 1 < nseg ? "," : "");
            std::printf("} keep={");
            for (int k = 0; k < nseg; ++k) std::printf("%d%s", keep[k], k + 1 < nseg ? "," : "");
            std::printf("}: %s %s; CPU max rel err conv %.2g recurrence %.2g commit %.2g\n",
                        test_seg_split ? "gates+seg_split" : "seg+commit (R>32, gates+seg_split skipped)",
                        d == 0 ? "bitwise" : "DIFF", ec, ey, es);
            ok = ok && d == 0 && ec < 1e-4 && ey < 1e-3 && es < 1e-3;
            for (int k = 0; k < nseg; ++k) { CK(cudaFree(sbase[k])); CK(cudaFree(sref[k])); }
            for (void* p : {(void*) d_qkv, (void*) d_z, (void*) d_x, (void*) d_rows, (void*) h_r, (void*) g_r, (void*) b_r,
                            (void*) y_r, (void*) h_f1, (void*) g_f1, (void*) b_f1, (void*) y_f1, (void*) o_f1,
                            yq_r, yq_f, yq_ss1, yq_ss2, (void*) h_s, (void*) y_s, (void*) h_f, (void*) g_f, (void*) b_f,
                            (void*) y_f, (void*) d_gates, (void*) h_ss1, (void*) g_ss1, (void*) b_ss1, (void*) y_ss1,
                            (void*) o_ss1, (void*) h_ss2, (void*) g_ss2, (void*) b_ss2, (void*) y_ss2, (void*) o_ss2,
                            (void*) d_hL, (void*) d_qL, (void*) d_gL, (void*) d_bL, (void*) st_tmp, (void*) d_eight})
                CK(cudaFree(p));
        }
        free_layer(L);
        return ok;
    }

    static bool parity_wide(cudaStream_t s, bool has_clusters) {
        std::mt19937 rng(131);
        const size_t SF = (size_t) S * HV * S + (size_t) C * 3;
        constexpr int W = kDecMaxT;
        Layer L = make_layer(14, 23, 14, rng);
        const std::vector<float> st0 = down(L.state, SF), cw = down(L.conv_w, (size_t) C * 4), gam = down(L.gamma, S);
        const std::vector<float> qkv = randn((size_t) W * C, 1.f, rng), z = randn((size_t) W * ZV, 1.f, rng),
                                 x = randn((size_t) W * N, 1.f, rng);
        float *d_qkv = upload(qkv), *d_z = upload(z), *d_x = upload(x);
        auto fbuf = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4 + 64)); CK(cudaMemset(p, 0xff, n * 4)); return p; };
        float *h = fbuf((size_t) W * C), *g = fbuf((size_t) W * HV), *b = fbuf((size_t) W * HV), *y = fbuf((size_t) W * ZV);
        float *h1 = fbuf((size_t) W * C), *g1 = fbuf((size_t) W * HV), *b1 = fbuf((size_t) W * HV), *y1 = fbuf((size_t) W * ZV);
        float *o_tmp = fbuf((size_t) W * ZV);
        void* yq;
        CK(cudaMalloc(&yq, (size_t) 2 * W * (ZV / 32) * 36 + 64));
        CK(cudaDeviceSynchronize());
        auto rec = [&](float* state, int row0, int T, float* hh, float* gg, float* bb, float* yy) {
            DecRecArgs a;
            a.state = state; a.qkv = d_qkv + (size_t) row0 * C; a.conv_w = L.conv_w; a.x = d_x + (size_t) row0 * N;
            a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = d_z + (size_t) row0 * ZV;
            a.gamma = L.gamma; a.h = hh + (size_t) row0 * C; a.gate = gg + (size_t) row0 * HV;
            a.beta = bb + (size_t) row0 * HV; a.y = yy + (size_t) row0 * ZV; a.o = o_tmp + (size_t) row0 * ZV;
            a.yq = yq; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
            if (has_clusters) {
                dec_gdn_rec(a, T, s);
            } else {
                dec_gdn_rec_split(a, T, s);
                dec_gdn_rec_norm(a, T, s);
            }
        };
        bool ok = true;
        long long d = 0;
        double ma = 0;
        rec(L.state, 0, W, h, g, b, y);
        for (int T = 1; T < W; ++T) {
            rec(L.state, 0, T, h1, g1, b1, y1);
            CK(cudaStreamSynchronize(s));
            d += cmp_f("wide h", h, h1, (size_t) T * C, ma) + cmp_f("wide gate", g, g1, (size_t) T * HV, ma) +
                 cmp_f("wide beta", b, b1, (size_t) T * HV, ma) + cmp_f("wide y", y, y1, (size_t) T * ZV, ma);
        }
        const CpuSeg c = cpu_seg(st0, qkv, z, cw, gam, down(g, (size_t) W * HV), down(b, (size_t) W * HV), W);
        const std::vector<float> hw = down(h, (size_t) W * C), yw = down(y, (size_t) W * ZV);
        const double ec = max_err(hw.data(), c.h.data(), c.h.size()), ey = max_err(yw.data(), c.y.data(), c.y.size());
        {
            float* s2 = upload(st0);
            std::vector<SegRow> rows(W + 5);
            for (int j = 0; j < W; ++j) rows[j] = SegRow{L.state, 0, j, W, W, 0, 100 + j};
            for (int j = 0; j < 5; ++j) rows[W + j] = SegRow{s2, W, j, 5, 5, 1, 100 + j};
            SegRow* d_rows = upload(rows);
            float *hs = fbuf((size_t) (W + 5) * C), *gs = fbuf((size_t) (W + 5) * HV), *bs = fbuf((size_t) (W + 5) * HV),
                  *ys = fbuf((size_t) (W + 5) * ZV), *os = fbuf((size_t) (W + 5) * ZV),
                  *dgates = fbuf((size_t) 2 * (W + 5) * HV), *qkv2 = nullptr, *z2 = nullptr, *x2 = nullptr;
            std::vector<float> q2(qkv), zz(z), xx(x);
            q2.insert(q2.end(), qkv.begin(), qkv.begin() + (size_t) 5 * C);
            zz.insert(zz.end(), z.begin(), z.begin() + (size_t) 5 * ZV);
            xx.insert(xx.end(), x.begin(), x.begin() + (size_t) 5 * N);
            qkv2 = upload(q2); z2 = upload(zz); x2 = upload(xx);
            CK(cudaDeviceSynchronize());
            DecRecArgs a;
            a.qkv = qkv2; a.conv_w = L.conv_w; a.x = x2; a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt;
            a.ssm_a = L.ssm_a; a.z = z2; a.gamma = L.gamma; a.h = hs; a.gate = gs; a.beta = bs; a.y = ys;
            a.o = os; a.yq = yq; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
            if (has_clusters) {
                dec_gdn_rec_seg(a, d_rows, 0, W + 5, W, s);
            } else {
                dec_gdn_gates(a, W + 5, dgates, s);
                dec_gdn_rec_seg_split(a, d_rows, 0, W + 5, W, W + 5, s, nullptr, 0, 0, dgates, true);
            }
            rec(L.state, 0, 5, h1, g1, b1, y1);
            CK(cudaStreamSynchronize(s));
            d += cmp_f("seg wide h", h, hs, (size_t) W * C, ma) + cmp_f("seg wide y", y, ys, (size_t) W * ZV, ma);
            d += cmp_f("seg 5 h", h1, hs + (size_t) W * C, (size_t) 5 * C, ma) +
                 cmp_f("seg 5 y", y1, ys + (size_t) W * ZV, (size_t) 5 * ZV, ma);
            for (void* p : {(void*) s2, (void*) d_rows, (void*) hs, (void*) gs, (void*) bs, (void*) ys,
                            (void*) os, (void*) dgates, (void*) qkv2, (void*) z2, (void*) x2})
                CK(cudaFree(p));
        }
        double es = 0;
        {
            const int keep = 12;
            const std::vector<float> hL = randn((size_t) W * C, 0.1f, rng), qL = randn((size_t) W * C, 1.f, rng),
                                     gL = randn((size_t) W * HV, 0.3f, rng), bL = randn((size_t) W * HV, 0.3f, rng);
            float *d_hL = upload(hL), *d_qL = upload(qL), *d_gL = upload(gL), *d_bL = upload(bL),
                  *sa = upload(st0), *sb = upload(st0);
            int32_t* nk;
            CK(cudaMalloc(&nk, 12));
            const int32_t ks[3] = {keep, 8, keep - 8};
            CK(cudaMemcpy(nk, ks, sizeof ks, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            auto commit = [&](float* st, int row0, int which, int max_n) {
                GdnCommitLayers a;
                a.state = st; a.h = d_hL + (size_t) row0 * C; a.qkv = d_qL + (size_t) row0 * C;
                a.gate = d_gL + (size_t) row0 * HV; a.beta = d_bL + (size_t) row0 * HV;
                a.state_stride = SF; a.h_stride = (size_t) W * C; a.gb_stride = (size_t) W * HV;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = 1; a.n_keep = nk + which;
                gdn_commit_layers(a, s, 32, max_n);
            };
            commit(sa, 0, 0, keep);
            commit(sb, 0, 1, 8);
            commit(sb, 8, 2, 4);
            CK(cudaStreamSynchronize(s));
            d += cmp_f("commit 12 vs 8+4", sa, sb, SF, ma);
            const std::vector<float> cc = cpu_commit(st0, hL.data(), qL.data(), gL.data(), bL.data(), keep);
            const std::vector<float> got = down(sa, SF);
            es = max_err(got.data(), cc.data(), SF);
            for (void* p : {(void*) d_hL, (void*) d_qL, (void*) d_gL, (void*) d_bL, (void*) sa, (void*) sb, (void*) nk})
                CK(cudaFree(p));
        }
        std::printf("[N=%d HV=%d] wide windows (up to %d rows): rows across widths %s; CPU max rel err conv %.2g recurrence %.2g "
                    "commit %.2g\n", N, HV, W, d == 0 ? "bitwise" : "DIFF", ec, ey, es);
        ok = d == 0 && ec < 1e-4 && ey < 1e-3 && es < 1e-3;
        for (void* p : {(void*) d_qkv, (void*) d_z, (void*) d_x, (void*) h, (void*) g, (void*) b, (void*) y,
                        (void*) h1, (void*) g1, (void*) b1, (void*) y1, (void*) o_tmp, yq})
            CK(cudaFree(p));
        free_layer(L);
        return ok;
    }

    static void bench(cudaStream_t s, bool has_clusters) {
        std::mt19937 rng(7);
        constexpr int NL = 12;
        const int types[NL][3] = {{23, 21, 14}, {14, 14, 14}, {12, 12, 13}, {14, 23, 14}, {13, 23, 12}, {14, 21, 14},
                                  {23, 12, 14}, {14, 13, 21}, {12, 21, 23}, {14, 14, 14}, {23, 23, 13}, {14, 21, 14}};
        std::vector<Layer> Ls;
        size_t tot = 0, totw[3] = {0, 0, 0};
        for (auto& t : types) {
            Ls.push_back(make_layer(t[0], t[1], t[2], rng));
            tot += Ls.back().bytes;
            totw[0] += mat_bytes(t[0], N, C) + mat_bytes(t[1], N, ZV);
            totw[1] += (size_t) S * HV * S * 4 + (size_t) C * 16 + 2 * (size_t) HV * N * 2;
            totw[2] += mat_bytes(t[2], ZV, N);
        }
        std::printf("bench [N=%d HV=%d]: %d layers, %.1f MB per layer on average (in %.1f, rec %.1f, out %.1f)\n",
                    N, HV, NL, tot / 1e6 / NL, totw[0] / 1e6 / NL, totw[1] / 1e6 / NL, totw[2] / 1e6 / NL);
        Bufs b = make_bufs();
        float* x = upload(randn((size_t) kMaxWinT * N, 1.f, rng));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const char* names[4] = {"in-proj", "conv+ab+rec", "out-proj", "whole"};
        const int masks[4] = {1, 2, 4, 7};
        for (int T : {1, 2, 3, 4, 6, 8, 12, 16}) {
            for (int k = 0; k < 4; ++k) {
                double us[4] = {0.0, 0.0, 0.0, 0.0};
                for (int path = 0; path < 4; ++path) {
                    if (path == 1 && !has_clusters) continue;
                    g_gdnf = path;
                    cudaGraph_t g;
                    cudaGraphExec_t ge;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    {
                        PdlScope ps(true, true);
                        for (const Layer& L : Ls) {
                            if (path == 0) run_ref(L, x, b, T, s, masks[k]);
                            else run_gdnf(L, x, b, T, s, masks[k], true);
                        }
                    }
                    CK(cudaStreamEndCapture(s, &g));
                    CK(cudaGraphInstantiate(&ge, g, 0));
                    for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, s));
                    const int R = 20;
                    CK(cudaEventRecord(e0, s));
                    for (int i = 0; i < R; ++i) CK(cudaGraphLaunch(ge, s));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    us[path] = ms * 1000.0 / R / NL;
                    CK(cudaGraphExecDestroy(ge));
                    CK(cudaGraphDestroy(g));
                }
                const double bytes = (k == 3 ? (double) tot : (double) totw[k]) / NL;
                std::printf("T=%2d %-12s ref %6.2f us (%5.0f GB/s)  gdnf1 %6.2f  gdnf2 %6.2f  gdnf3 %6.2f us (%5.0f GB/s)\n",
                            T, names[k], us[0], bytes / us[0] / 1e3, us[1], us[2], us[3], bytes / us[3] / 1e3);
            }
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaFree(x));
        free_bufs(b);
        for (Layer& L : Ls) free_layer(L);
    }
};

// ple_hist_gather / ple_hist_scatter: shuffled slots up to kBatchVerifyMaxT (16), per-segment keep counts.
bool parity_ple_hist(cudaStream_t s) {
    constexpr int kMaxSlots = kBatchVerifyMaxT;
    const int64_t n = 4 * 1000 + 37;
    std::mt19937 rng(7);
    bool ok = true;
    for (int trial = 0; trial < 8; ++trial) {
        const int S_cnt = (trial == 7) ? kMaxSlots : (1 + (int) (rng() % kMaxSlots));
        std::vector<int> perm(kMaxSlots);
        for (int i = 0; i < kMaxSlots; ++i) perm[(size_t) i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<float> hs((size_t) kMaxSlots * n), hw((size_t) S_cnt * n);
        for (auto& v : hs) v = (float) (rng() % 100000) / 7.0f;
        for (auto& v : hw) v = (float) (rng() % 100000) / 11.0f;
        float *d_hist, *d_work;
        float** d_tab;
        SegRow* d_rows;
        CK(cudaMalloc(&d_hist, hs.size() * 4)); CK(cudaMalloc(&d_work, hw.size() * 4));
        CK(cudaMalloc(&d_tab, kMaxSlots * sizeof(float*))); CK(cudaMalloc(&d_rows, kMaxSlots * sizeof(SegRow)));
        CK(cudaMemcpy(d_hist, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_work, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float*> tab(kMaxSlots);
        for (int i = 0; i < kMaxSlots; ++i) tab[(size_t) i] = d_hist + (size_t) i * n;
        CK(cudaMemcpy(d_tab, tab.data(), kMaxSlots * sizeof(float*), cudaMemcpyHostToDevice));
        std::vector<SegRow> rows((size_t) S_cnt);
        for (int t = 0; t < S_cnt; ++t) {
            SegRow e{};
            e.row0 = t; e.j = 0; e.n = 1; e.n_keep = (int) (rng() % 2); e.slot = perm[(size_t) t];
            rows[(size_t) t] = e;
        }
        CK(cudaMemcpy(d_rows, rows.data(), (size_t) S_cnt * sizeof(SegRow), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        ple_hist_gather(d_work, d_tab, d_rows, n, S_cnt, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> got(hw.size());
        CK(cudaMemcpy(got.data(), d_work, got.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < S_cnt; ++t)
            for (int64_t i = 0; i < n; ++i)
                if (got[(size_t) t * n + i] != hs[(size_t) rows[(size_t) t].slot * n + i]) ok = false;
        CK(cudaMemcpy(d_work, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        ple_hist_scatter(d_tab, d_work, d_rows, n, S_cnt, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> after(hs.size());
        CK(cudaMemcpy(after.data(), d_hist, after.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> want = hs;
        for (int t = 0; t < S_cnt; ++t)
            if (rows[(size_t) t].n_keep > 0)
                for (int64_t i = 0; i < n; ++i) want[(size_t) rows[(size_t) t].slot * n + i] = hw[(size_t) t * n + i];
        if (after != want) ok = false;
        cudaFree(d_hist); cudaFree(d_work); cudaFree(d_tab); cudaFree(d_rows);
    }
    std::printf("ple_hist gather/scatter (up to %d slots): %s\n", kMaxSlots, ok ? "ok" : "MISMATCH");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    int dev = 0;
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 90
    const bool has_clusters = false;
#else
    const bool has_clusters = p.major >= 9;
#endif
    std::printf("%s (cc %d.%d, clusters=%s): %d SMs, L2 %d MB, smem/block opt-in %zu KB\n",
                p.name, p.major, p.minor, has_clusters ? "on" : "off",
                p.multiProcessorCount, p.l2CacheSize >> 20, p.sharedMemPerBlockOptin >> 10);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const std::string mode = argc > 1 ? argv[1] : "";
    CK(cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&g_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g_join, cudaEventDisableTiming));

    using Qwen35B = GdnSuite<2048, 16, 32>;
    using Qwen122B = GdnSuite<2560, 16, 48>;

    const bool do_parity = (mode != "--bench-only");
    bool ok = true;
    if (do_parity) {
        ok = Qwen35B::parity_gdnf(s, has_clusters) &&
             Qwen35B::parity_seg(s, has_clusters) &&
             Qwen35B::parity_wide(s, has_clusters) &&
             Qwen122B::parity_gdnf(s, has_clusters) &&
             Qwen122B::parity_seg(s, has_clusters) &&
             Qwen122B::parity_wide(s, has_clusters) &&
             parity_ple_hist(s);
        std::printf("dec_gdn_parity: %s\n", ok ? "PASS (bitwise, 2048 & 2560, T=1..16 + Ada seg_split)" : "FAIL");
    }
    if (ok && (mode == "--bench" || mode == "--bench-only" || mode == "--bench-all")) {
        Qwen35B::bench(s, has_clusters);
        if (mode == "--bench-all") Qwen122B::bench(s, has_clusters);
    }
    return ok ? 0 : 1;
}
