// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),  rs[c] = rsqrt(mean(R'[c]^2) + eps)
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs (on the fly)
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo), plus optional inline q8_1 of mixed (32 cols/CTA)
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 2;      // rows per down CTA (130 CTAs at LR=256; >=3 CTAs/SM = 138 slots on 46 SMs -> 1 wave)
constexpr int DOWN_THREADS = 160;
constexpr int UP_THREADS = 256;
constexpr int UP_COLS = 32;       // 8 warps x 4 cols = 32 cols = one full Q8_1 block per token (64 CTAs at N=2048 -> 1 wave)

struct HcQ81 {
    half2 ds;
    int8_t qs[32];
};

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    HcQ81* xq[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    bool apply;
    float eps;
};

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// Four signed int8 bytes unpacked to exact IEEE-754 floats via byte-perm (0 ULP across [-128, 127]).
__device__ __forceinline__ float4 i8x4_f(uint32_t q) {
    const uint32_t u = q ^ 0x80808080u;
    return make_float4(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f);
}

// Exact PTX match for native_quantize_q8_1 (--use_fast_math: FTZ abs/add/max + approx FTZ div).
__device__ __forceinline__ float abs_ftz(float a) {
    float r;
    asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float max_ftz(float a, float b) {
    float r;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void hc8_q8_1_store_native(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = abs_ftz(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = max_ftz(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum = add_ftz(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = roundf(div_approx_ftz(xi, d));
        q = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
    }
    y[ib].qs[lane] = q;
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    pdl_wait();
    __shared__ float red[32];
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    float w = 0.0f;
    if (p.apply) w = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(p.bo[t][i], w, v);
            p.R_out[t][(size_t) c * n + i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) s += red[k];
        p.rs[t][c] = rsqrtf(s / (float) n + p.eps);
    }
}
__global__ void __launch_bounds__(256, 4) hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// DOWN_ROWS rows of [q_down; q_inject] per CTA; streams 4-float sub-chunks at a time to stay well under 64 regs/thread
// so >= 3 CTAs/SM (138 slots >= 130 blocks at LR=256) execute in a single wave even at MAX_T = 8.
template <int MAX_T>
__device__ void hc8_down(const Hc8Gr& p, int blk) {
    pdl_wait();
    __shared__ float red[DOWN_THREADS / 32][DOWN_ROWS][MAX_T];
    const int D = p.n * p.hc, gpr = D / G8, nrows = p.lr + p.ninj;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(blk * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    float acc[DOWN_ROWS][MAX_T];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[r][t] = 0.0f;

    for (int g = threadIdx.x; g < gpr; g += DOWN_THREADS) {
        const int col0 = g * G8, c = col0 / p.n;
        const uint4 qa0 = __ldg(reinterpret_cast<const uint4*>(q[0] + col0) + 0);
        const uint4 qb0 = __ldg(reinterpret_cast<const uint4*>(q[0] + col0) + 1);
        const uint4 qa1 = __ldg(reinterpret_cast<const uint4*>(q[1] + col0) + 0);
        const uint4 qb1 = __ldg(reinterpret_cast<const uint4*>(q[1] + col0) + 1);
        const uint32_t w0[8] = {qa0.x, qa0.y, qa0.z, qa0.w, qb0.x, qb0.y, qb0.z, qb0.w};
        const uint32_t w1[8] = {qa1.x, qa1.y, qa1.z, qa1.w, qb1.x, qb1.y, qb1.z, qb1.w};
        const float sc0 = f16f(__ldg(s[0] + g));
        const float sc1 = f16f(__ldg(s[1] + g));

        float d[DOWN_ROWS][MAX_T];
#pragma unroll
        for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) d[r][t] = 0.0f;

        const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
        for (int j = 0; j < G8 / 4; ++j) {
            const float4 wn = __ldg(w4 + j);
            const float4 qf0 = i8x4_f(w0[j]);
            const float4 qf1 = i8x4_f(w1[j]);
            const float4 wq0 = make_float4(qf0.x * wn.x, qf0.y * wn.y, qf0.z * wn.z, qf0.w * wn.w);
            const float4 wq1 = make_float4(qf1.x * wn.x, qf1.y * wn.y, qf1.z * wn.z, qf1.w * wn.w);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < p.T) {
                    const float4 v = __ldg(reinterpret_cast<const float4*>(src_of(p, t) + col0) + j);
                    d[0][t] = fmaf(wq0.x, v.x, d[0][t]);
                    d[0][t] = fmaf(wq0.y, v.y, d[0][t]);
                    d[0][t] = fmaf(wq0.z, v.z, d[0][t]);
                    d[0][t] = fmaf(wq0.w, v.w, d[0][t]);
                    d[1][t] = fmaf(wq1.x, v.x, d[1][t]);
                    d[1][t] = fmaf(wq1.y, v.y, d[1][t]);
                    d[1][t] = fmaf(wq1.z, v.z, d[1][t]);
                    d[1][t] = fmaf(wq1.w, v.w, d[1][t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < p.T) {
                const float rs = __ldg(p.rs[t] + c);
                acc[0][t] = fmaf(sc0 * rs, d[0][t], acc[0][t]);
                acc[1][t] = fmaf(sc1 * rs, d[1][t], acc[1][t]);
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) red[warp][r][t] = v;
            }
        }
    __syncthreads();
    if ((int) threadIdx.x < DOWN_ROWS * MAX_T) {
        const int r = threadIdx.x / MAX_T, t = threadIdx.x % MAX_T, k = blk * DOWN_ROWS + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (DOWN_THREADS >> 5); ++w) v += red[w][r][t];
            if (k < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[t][k] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[t][k - p.lr] = v;
            }
        }
    }
}
template <int MAX_T>
__global__ void __launch_bounds__(DOWN_THREADS, 3) hc8_down_kernel(Hc8Gr p) { hc8_down<MAX_T>(p, blockIdx.x); }

// 32 output columns (one full Q8_1 block per token) per CTA:
// - 4-plane bank-conflict-free `slo_p[4][MAX_T][MAX_LR_/4]` staging
// - per-stream accumulator reuse + SIMT-parallel `lane < p.T` epilogue across all T tokens simultaneously
// - __launch_bounds__(256, 3): >= 3 CTAs/SM (138 slots >= 64 blocks at N=2048) -> single-wave execution for all T=1..8
template <int MAX_T, int MAX_LR_>
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    pdl_wait();
    __shared__ float slo_p[4][MAX_T][MAX_LR_ / 4];
    __shared__ float smix[MAX_T][UP_COLS + 1];
    const int lr = p.lr;
    for (int i = threadIdx.x; i < p.T * lr; i += UP_THREADS) {
        const int t = i / lr, rem = i - t * lr;
        slo_p[rem & 3][t][rem >> 2] = p.lo[t][rem];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d0 = blk * UP_COLS;
    const int nch = lr / 4;
#pragma unroll 1
    for (int sub = 0; sub < UP_COLS / (UP_THREADS / 32); ++sub) {
        const int dd = warp * (UP_COLS / (UP_THREADS / 32)) + sub;
        const int d = d0 + dd;
        if (d >= p.n) break;
        float m_my = 0.0f;
#pragma unroll 1
        for (int c = 0; c < p.hc; ++c) {
            const size_t row = (size_t) c * p.n + d;
            const uint32_t* qr = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
            const uint16_t* sr = p.su + row * p.su_row;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < MAX_LR_ / 128; ++j) {
                const int ch = lane + 32 * j;
                if (ch < nch) {
                    const float4 qf = i8x4_f(__ldg(qr + ch));
                    const float sc = f16f(__ldg(sr + ch / (G8 / 4)));
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < p.T) {
                            const float lx = slo_p[0][t][ch];
                            const float ly = slo_p[1][t][ch];
                            const float lz = slo_p[2][t][ch];
                            const float lw = slo_p[3][t][ch];
                            float v = qf.x * lx;
                            v = fmaf(qf.y, ly, v);
                            v = fmaf(qf.z, lz, v);
                            v = fmaf(qf.w, lw, v);
                            acc[t] = fmaf(sc, v, acc[t]);
                        }
                    }
                }
            }
            float my_dot = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < p.T) {
                    float v = acc[t];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (lane == t) my_dot = v;
                }
            }
            if (lane < p.T) {
                const float* src = src_of(p, lane);
                const size_t i = (size_t) c * p.n + d;
                const float xn = __ldg(src + i) * __ldg(p.w_norm + i) * __ldg(p.rs[lane] + c);
                m_my = fmaf(xn, 1.0f / (1.0f + expf(-my_dot)), m_my);
            }
        }
        if (lane < p.T) smix[lane][dd] = m_my / (float) p.hc;
    }
    __syncthreads();
    if (warp < p.T) {
        const float xi = smix[warp][lane];
        p.mixed[warp][d0 + lane] = xi;
        if (p.xq[warp] != nullptr) hc8_q8_1_store_native(xi, p.xq[warp], blk, lane);
    }
}
template <int MAX_T, int MAX_LR_>
__global__ void __launch_bounds__(UP_THREADS, 3) hc8_up_kernel(Hc8Gr p) { hc8_up<MAX_T, MAX_LR_>(p, blockIdx.x); }

template <int MAX_T>
void launch_hc8_down_up(const Hc8Gr& p, cudaStream_t st) {
    const unsigned down_blocks = (unsigned) ((p.lr + p.ninj + DOWN_ROWS - 1) / DOWN_ROWS);
    const unsigned up_blocks = (unsigned) (p.n / UP_COLS);
    launch_pdl(hc8_down_kernel<MAX_T>, dim3(down_blocks), dim3(DOWN_THREADS), 0, st, p);
    if (p.lr <= 256)
        launch_pdl(hc8_up_kernel<MAX_T, 256>, dim3(up_blocks), dim3(UP_THREADS), 0, st, p);
    else
        launch_pdl(hc8_up_kernel<MAX_T, MAX_LR>, dim3(up_blocks), dim3(UP_THREADS), 0, st, p);
}

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
        p.xq[t] = static_cast<HcQ81*>(x.xq);
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(hc8_norm_kernel, dim3((unsigned) hc, (unsigned) n_tok), dim3(256), 0, st, p);
    if (n_tok <= 1) launch_hc8_down_up<1>(p, st);
    else if (n_tok <= 2) launch_hc8_down_up<2>(p, st);
    else if (n_tok <= 4) launch_hc8_down_up<4>(p, st);
    else launch_hc8_down_up<MT>(p, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
