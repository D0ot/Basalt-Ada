// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),
//          rs[c] = rsqrt(mean(R'[c]^2) + eps),  xn = (R' * w_norm) * rs (when xn scratch is supplied)
//   down : 1 warp per output row of [q_down; q_inject], cooperatively staging 512-float tiles of xn into shared memory
//          so every global activation and int8 weight load is 128-byte coalesced across the warp
//   up   : 1 warp per output column d (256 CTAs at n_embd=2048), reading xn once and coalescing mixed[t][d0..d0+7]
//
// Every token's values come from the same operations in the same order whatever the token count or column.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int NORM_THREADS = 256;
constexpr int DOWN_WARPS = 4;                  // 4 rows per CTA -> 65 CTAs at N=2048/LR=256, 81 CTAs at N=2560/LR=320
constexpr int DOWN_THREADS = DOWN_WARPS * 32;  // 128 threads
constexpr int DOWN_TILEV = 512;                // 512 floats/token per tile (16 KiB shared memory at MT=8 -> 3 CTAs/SM)
constexpr int UP_WARPS = 8;                    // 8 cols per CTA -> 256 CTAs at N=2048 (92.8% wave balance on 46 SMs)
constexpr int UP_THREADS = UP_WARPS * 32;      // 256 threads

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    float* xn;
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
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    __shared__ float red[NORM_THREADS / 32];
    __shared__ float s_inv;
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    const float* wn = p.w_norm + (size_t) c * n;
    float* ro = p.apply ? (p.R_out[t] + (size_t) c * n) : nullptr;
    float* xn = p.xn ? (p.xn + ((size_t) t * p.hc + c) * n) : nullptr;
    const float w = p.apply ? (2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc))) : 0.0f;

    constexpr int kHeld = 16;   // covers n <= 4096 in registers without re-reading R or R_out
    if (n <= kHeld * NORM_THREADS) {
        float vr[kHeld];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < kHeld; ++k) {
            const int i = threadIdx.x + k * NORM_THREADS;
            if (i < n) {
                float v = r[i];
                if (p.apply) {
                    v = fmaf(p.bo[t][i], w, v);
                    ro[i] = v;
                }
                vr[k] = v;
                ss = fmaf(v, v, ss);
            }
        }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.0f;
            for (int k = 0; k < NORM_THREADS / 32; ++k) s += red[k];
            const float inv = rsqrtf(s / (float) n + p.eps);
            p.rs[t][c] = inv;
            s_inv = inv;
        }
        if (xn != nullptr) {
            __syncthreads();
            const float inv = s_inv;
#pragma unroll
            for (int k = 0; k < kHeld; ++k) {
                const int i = threadIdx.x + k * NORM_THREADS;
                if (i < n) xn[i] = (vr[k] * __ldg(wn + i)) * inv;
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NORM_THREADS) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(p.bo[t][i], w, v);
            ro[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < NORM_THREADS / 32; ++k) s += red[k];
        const float inv = rsqrtf(s / (float) n + p.eps);
        p.rs[t][c] = inv;
        s_inv = inv;
    }
    if (xn != nullptr) {
        __syncthreads();
        const float inv = s_inv;
        const float* src = p.apply ? ro : r;
        for (int i = threadIdx.x; i < n; i += NORM_THREADS) {
            xn[i] = (src[i] * __ldg(wn + i)) * inv;
        }
    }
}
__global__ void __launch_bounds__(NORM_THREADS) hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// 1 warp per output row of [q_down; q_inject], cooperatively staging 512-float tiles of xn into shared memory
__device__ void hc8_down(const Hc8Gr& p, int blk) {
    __shared__ __align__(16) float tile[MT * DOWN_TILEV];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int D = p.n * p.hc, nrows = p.lr + p.ninj;
    const int row = blk * DOWN_WARPS + warp;
    const bool active = row < nrows;
    const int8_t* q_row = nullptr;
    const uint16_t* s_row = nullptr;
    if (active) {
        if (row < p.lr) {
            q_row = p.qd + (size_t) row * D;
            s_row = p.sd + (size_t) row * p.sd_row;
        } else {
            q_row = p.qi + (size_t) (row - p.lr) * D;
            s_row = p.si + (size_t) (row - p.lr) * p.si_row;
        }
    }

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    const bool xn_aligned = p.xn != nullptr && ((reinterpret_cast<uintptr_t>(p.xn) & 15u) == 0);
    float4* const tile4 = reinterpret_cast<float4*>(tile);

    for (int base = 0; base < D; base += DOWN_TILEV) {
        const int tv = min(DOWN_TILEV, D - base);
        const int nq4 = tv >> 2;

        uint32_t wv[4];
        float sc[4];
        if (active && tv == DOWN_TILEV) {
            const uint32_t* qr4 = reinterpret_cast<const uint32_t*>(q_row + base);
            const int g0 = (base >> 5) + (lane >> 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wv[j] = __ldg(qr4 + 32 * j + lane);
                sc[j] = f16f(__ldg(s_row + g0 + 4 * j));
            }
        }

        __syncthreads();
        if (xn_aligned) {
            const float4* src4 = reinterpret_cast<const float4*>(p.xn);
            const int total4 = p.T * nq4;
            for (int i = tid; i < total4; i += DOWN_THREADS) {
                const int t = i / nq4, off = i - t * nq4;
                tile4[t * (DOWN_TILEV / 4) + off] = __ldg(src4 + ((size_t) t * D + base) / 4 + off);
            }
        } else if (p.xn != nullptr) {
            const int total = p.T * tv;
            for (int i = tid; i < total; i += DOWN_THREADS) {
                const int t = i / tv, off = i - t * tv;
                tile[t * DOWN_TILEV + off] = __ldg(p.xn + (size_t) t * D + base + off);
            }
        } else {
            for (int t = 0; t < p.T; ++t) {
                const float* src = src_of(p, t);
                for (int off = tid; off < tv; off += DOWN_THREADS) {
                    const int idx = base + off;
                    tile[t * DOWN_TILEV + off] = (src[idx] * __ldg(p.w_norm + idx)) * p.rs[t][idx / p.n];
                }
            }
        }
        __syncthreads();

        if (!active) continue;
        if (tv == DOWN_TILEV) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q0 = s8(wv[j], 0), q1 = s8(wv[j], 1), q2 = s8(wv[j], 2), q3 = s8(wv[j], 3);
                const int off4 = 32 * j + lane;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < p.T) {
                        const float4 xv = tile4[t * (DOWN_TILEV / 4) + off4];
                        float d = q0 * xv.x;
                        d = fmaf(q1, xv.y, d);
                        d = fmaf(q2, xv.z, d);
                        d = fmaf(q3, xv.w, d);
                        acc[t] = fmaf(sc[j], d, acc[t]);
                    }
                }
            }
        } else {
            const uint32_t* qr4 = reinterpret_cast<const uint32_t*>(q_row + base);
            const int g0 = (base >> 5) + (lane >> 3);
            for (int j = 0; j < 4; ++j) {
                const int off4 = 32 * j + lane;
                if (off4 >= nq4) break;
                const uint32_t w = __ldg(qr4 + off4);
                const float s = f16f(__ldg(s_row + g0 + 4 * j));
                const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < p.T) {
                        const float4 xv = tile4[t * (DOWN_TILEV / 4) + off4];
                        float d = q0 * xv.x;
                        d = fmaf(q1, xv.y, d);
                        d = fmaf(q2, xv.z, d);
                        d = fmaf(q3, xv.w, d);
                        acc[t] = fmaf(s, d, acc[t]);
                    }
                }
            }
        }
    }

    if (!active) return;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == t) {
                if (row < p.lr) {
                    const float x = v / (float) p.hc;
                    p.lo[t][row] = x / (1.0f + expf(-x));
                } else {
                    p.inj_out[t][row - p.lr] = v;
                }
            }
        }
    }
}
__global__ void __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) { hc8_down(p, blockIdx.x); }

// one warp per output column d: the hc rows c*n + d, lo staged in shared memory; a lane takes 4-value chunks
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    __shared__ __align__(16) float slo[MT * MAX_LR];
    __shared__ float smix[MT][UP_WARPS];
    const int lr = p.lr;
    for (int i = threadIdx.x; i < p.T * lr; i += UP_THREADS) slo[i] = p.lo[i / lr][i % lr];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d0 = blk * UP_WARPS;
    const int d = d0 + warp;
    const int D = p.n * p.hc;
    if (d < p.n) {
        const int nch = lr / 4;   // chunks of 4 per row
        float part[MAX_HC][MT];
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
            for (int t = 0; t < MT; ++t) part[c][t] = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            if (c < p.hc) {
                const size_t row = (size_t) c * p.n + d;
                const uint32_t* qr = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
                const uint16_t* sr = p.su + row * p.su_row;
#pragma unroll
                for (int j = 0; j < MAX_LR / 128; ++j) {
                    const int ch = lane + 32 * j;
                    if (ch < nch) {
                        const uint32_t w = __ldg(qr + ch);
                        const float sc = f16f(__ldg(sr + (ch / (G8 / 4))));
                        const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                        for (int t = 0; t < MT; ++t) {
                            if (t < p.T) {
                                const float4 l = *reinterpret_cast<const float4*>(slo + t * lr + 4 * ch);
                                float v = q0 * l.x;
                                v = fmaf(q1, l.y, v);
                                v = fmaf(q2, l.z, v);
                                v = fmaf(q3, l.w, v);
                                part[c][t] = fmaf(sc, v, part[c][t]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (c < p.hc && t < p.T)
                    for (int o = 16; o > 0; o >>= 1) part[c][t] += __shfl_xor_sync(0xffffffffu, part[c][t], o);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T && lane == t) {
                const float* src = p.xn != nullptr ? nullptr : src_of(p, t);
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < MAX_HC; ++c) {
                    if (c < p.hc) {
                        const size_t i = (size_t) c * p.n + d;
                        const float xni = p.xn != nullptr
                            ? __ldg(p.xn + (size_t) t * D + i)
                            : (src[i] * __ldg(p.w_norm + i)) * p.rs[t][c];
                        m = fmaf(xni, 1.0f / (1.0f + expf(-part[c][t])), m);
                    }
                }
                smix[t][warp] = m / (float) p.hc;
            }
        }
    }
    __syncthreads();
    if (warp < p.T && lane < UP_WARPS && d0 + lane < p.n) {
        p.mixed[warp][d0 + lane] = smix[warp][lane];
    }
}
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up(p, blockIdx.x); }

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream, float* xn_scratch) {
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
        vd.rows % 4 != 0 || (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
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
    }
    p.xn = xn_scratch;
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    hc8_norm_kernel<<<dim3((unsigned) hc, (unsigned) n_tok), NORM_THREADS, 0, st>>>(p);
    hc8_down_kernel<<<(unsigned) ((p.lr + p.ninj + DOWN_WARPS - 1) / DOWN_WARPS), DOWN_THREADS, 0, st>>>(p);
    hc8_up_kernel<<<(unsigned) ((n_embd + UP_WARPS - 1) / UP_WARPS), UP_THREADS, 0, st>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
