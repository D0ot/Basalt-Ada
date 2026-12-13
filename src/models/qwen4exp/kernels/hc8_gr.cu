// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),
//          rs[c] = rsqrt(mean(R'[c]^2) + eps),  xn = (R' * w_norm) * rs (when xn scratch is supplied)
//   down : 4 warps cooperate per 2 or 3 output rows of [q_down; q_inject], reading 128-bit uint4 weight chunks (16 int8s,
//          1 f16 scale per chunk), hoisting int8->fp32 unpack outside the token loop, and reusing xn across rows in registers
//   up   : 8-lane sub-warps (1 lane = one 32-value scale group = two uint4 loads), 4 contiguous columns per warp for 100%
//          coalesced 1024-byte row reads, conflict-free padded lo staging (stride 9 float4s/group), and 3-step sub-warp reduction
//
// Every token's values come from the same operations in the same order whatever the token count, column, or xn_scratch.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
static_assert(MT <= 16, "hc8_up two-beat sub-warp lane8 epilogue supports MT <= 16");
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int NORM_THREADS = 128;
constexpr int DOWN_WPR = 4;
constexpr int DOWN_THREADS = DOWN_WPR * 32;
constexpr int UP_WARPS = 4;                    // 4 warps x 4 cols = 16 cols/CTA -> 128 CTAs at N=2048 (92.8% wave balance on 46 SMs)
constexpr int UP_THREADS = UP_WARPS * 32;      // 128 threads
constexpr int UP_Q8_WARPS = 8;                 // 8 warps x 4 cols = 32 cols/CTA = 1 full block_q8_1 -> 64 CTAs at N=2048
constexpr int UP_Q8_THREADS = UP_Q8_WARPS * 32;// 256 threads

struct Hc8Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Hc8Q81Block) == 36 && alignof(Hc8Q81Block) == 4);

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    Hc8Q81Block* xq[MT];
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
    bool write_q8;
    bool write_q8_ieee;
    float eps;
};
static_assert(sizeof(Hc8Gr) <= 4096, "Hc8Gr fits CUDA constant parameter bank");

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// Exact FTZ PTX primitives matching native_mmvq.cu (--use_fast_math) bit for bit on every finite/subnormal block.
__device__ __forceinline__ float abs_ftz(float a) {
    float r;
    asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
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
__device__ __forceinline__ float q8_1_finite_ftz(float v) {
    return abs_ftz(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}
__device__ __forceinline__ void hc8_q8_1_store_native(float xi, Hc8Q81Block* dst_row, int blk_idx, int lane) {
    float amax = abs_ftz(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = max_ftz(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
        sum = add_ftz(sum, __shfl_xor_sync(0xffffffffu, sum, o, 32));
    }
    const float d = q8_1_finite_ftz(div_approx_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(div_approx_ftz(xi, d));
        q = (int8_t) (qf > 127.0f ? 127.0f : qf < -127.0f ? -127.0f : qf);
    }
    Hc8Q81Block* blk = dst_row + blk_idx;
    blk->qs[lane] = q;
    if (lane == 0) blk->ds = make_half2(__float2half(q8_1_finite_ftz(d)), __float2half(q8_1_finite_ftz(sum)));
}
// Exact IEEE-754 PTX/intrinsics matching quantize_q8_1_rows / dm_route_kernel (iq_kernels.cu, built without --use_fast_math)
// bit for bit on Half-1 MoE FFN activations (v_.nat_xq_).
__device__ __forceinline__ void hc8_q8_1_store_ieee(float xi, Hc8Q81Block* dst_row, int blk_idx, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
        sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    Hc8Q81Block* blk = dst_row + blk_idx;
    blk->qs[lane] = q;
    if (lane == 0) blk->ds = q8_1_ds(d, sum);
}

// one CTA per (stream, token), vectorized float4 with register residency up to n <= 4096
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    __shared__ float red[NORM_THREADS / 32];
    __shared__ float s_inv;
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    const float* wn = p.w_norm + (size_t) c * n;
    const float* bo = p.apply ? p.bo[t] : nullptr;
    float* ro = p.apply ? (p.R_out[t] + (size_t) c * n) : nullptr;
    float* xn = p.xn ? (p.xn + ((size_t) t * p.hc + c) * n) : nullptr;
    const float w = p.apply ? (2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc))) : 0.0f;

    const bool aligned4 = (n % 4 == 0) &&
                          (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(wn) |
                             reinterpret_cast<uintptr_t>(bo) | reinterpret_cast<uintptr_t>(ro) |
                             reinterpret_cast<uintptr_t>(xn)) & 15u) == 0);

    constexpr int kHeld4 = 8;   // covers n <= 4096 in registers without re-reading R or R_out
    if (aligned4 && n <= kHeld4 * NORM_THREADS * 4) {
        const int n4 = n >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(r);
        const float4* wn4 = reinterpret_cast<const float4*>(wn);
        const float4* bo4 = reinterpret_cast<const float4*>(bo);
        float4* ro4 = reinterpret_cast<float4*>(ro);
        float4* xn4 = reinterpret_cast<float4*>(xn);
        float4 vr[kHeld4];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < kHeld4; ++k) {
            const int i = threadIdx.x + k * NORM_THREADS;
            if (i < n4) {
                float4 v = __ldg(r4 + i);
                if (p.apply) {
                    const float4 b = __ldg(bo4 + i);
                    v.x = fmaf(b.x, w, v.x);
                    v.y = fmaf(b.y, w, v.y);
                    v.z = fmaf(b.z, w, v.z);
                    v.w = fmaf(b.w, w, v.w);
                    ro4[i] = v;
                }
                vr[k] = v;
                ss = fmaf(v.x, v.x, ss);
                ss = fmaf(v.y, v.y, ss);
                ss = fmaf(v.z, v.z, ss);
                ss = fmaf(v.w, v.w, ss);
            }
        }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < NORM_THREADS / 32; ++k) s += red[k];
            const float inv = rsqrtf(s / (float) n + p.eps);
            p.rs[t][c] = inv;
            s_inv = inv;
        }
        if (xn4 != nullptr) {
            __syncthreads();
            const float inv = s_inv;
#pragma unroll
            for (int k = 0; k < kHeld4; ++k) {
                const int i = threadIdx.x + k * NORM_THREADS;
                if (i < n4) {
                    const float4 g = __ldg(wn4 + i);
                    xn4[i] = make_float4((vr[k].x * g.x) * inv, (vr[k].y * g.y) * inv,
                                         (vr[k].z * g.z) * inv, (vr[k].w * g.w) * inv);
                }
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NORM_THREADS) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(bo[i], w, v);
            ro[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
#pragma unroll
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

__device__ __forceinline__ float4 load_xn4(const Hc8Gr& p, int t, int idx4, int D4, bool xn_aligned) {
    if (xn_aligned) {
        return __ldg(reinterpret_cast<const float4*>(p.xn) + (size_t) t * D4 + idx4);
    }
    const int idx = idx4 << 2;
    if (p.xn != nullptr) {
        const float* xp = p.xn + (size_t) t * (D4 << 2) + idx;
        return make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
    }
    // Bitwise identical to hc8_norm's (R'[i] * w_norm[i]) * rs[t][c]
    const int c = idx / p.n;
    const float inv = p.rs[t][c];
    const float* src = src_of(p, t) + idx;
    const float* wn = p.w_norm + idx;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(wn)) & 15u) == 0) {
        const float4 r = *reinterpret_cast<const float4*>(src);
        const float4 g = __ldg(reinterpret_cast<const float4*>(wn));
        return make_float4((r.x * g.x) * inv, (r.y * g.y) * inv, (r.z * g.z) * inv, (r.w * g.w) * inv);
    }
    return make_float4((src[0] * __ldg(wn + 0)) * inv, (src[1] * __ldg(wn + 1)) * inv,
                       (src[2] * __ldg(wn + 2)) * inv, (src[3] * __ldg(wn + 3)) * inv);
}

// R output rows of [q_down; q_inject] per CTA, DOWN_WPR warps cooperatively split D in deterministic order.
// Each lane loads 128-bit uint4 weights (16 int8s = half a G8=32 group, 1 f16 scale), unpacks int8->fp32 once
// outside the token loop, and reuses each xn float4 across all R rows in registers.
template <int TB, int R, bool FastXn, int MinBlk = 1>
__global__ void __launch_bounds__(DOWN_THREADS, MinBlk) hc8_down_kernel(Hc8Gr p) {
    __shared__ float s_part[R][DOWN_WPR][TB];
    const int tid = threadIdx.x, w_loc = tid >> 5, lane = tid & 31;
    const int D = p.n * p.hc, nrows = p.lr + p.ninj;
    const int r0 = blockIdx.x * R;
    const uint4* qw[R];
    const uint16_t* sr[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const int r = min(r0 + rr, nrows - 1);
        qw[rr] = reinterpret_cast<const uint4*>(r < p.lr ? (p.qd + (size_t) r * D) : (p.qi + (size_t) (r - p.lr) * D));
        sr[rr] = r < p.lr ? (p.sd + (size_t) r * p.sd_row) : (p.si + (size_t) (r - p.lr) * p.si_row);
    }

    const int D4 = D >> 2, D16 = D >> 4;
    const int chunk = (D16 + DOWN_WPR - 1) / DOWN_WPR;
    const int j0 = w_loc * chunk;
    const int j1 = min(D16, j0 + chunk);
    const float4* const xn4 = FastXn ? reinterpret_cast<const float4*>(p.xn) : nullptr;

    float acc[R][TB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[rr][t] = 0.0f;

    for (int j = j0 + lane; j < j1; j += 32) {
        uint4 wv[R];
        float sc[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            wv[rr] = __ldg(qw[rr] + j);
            sc[rr] = f16f(__ldg(sr[rr] + (j >> 1)));
        }
        const int xoff = j << 2;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float q0[R], q1[R], q2[R], q3[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const uint32_t wk = (k == 0) ? wv[rr].x : (k == 1) ? wv[rr].y : (k == 2) ? wv[rr].z : wv[rr].w;
                const float s = sc[rr];
                q0[rr] = s8(wk, 0) * s; q1[rr] = s8(wk, 1) * s; q2[rr] = s8(wk, 2) * s; q3[rr] = s8(wk, 3) * s;
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float4 x = FastXn ? __ldg(xn4 + (size_t) t * D4 + xoff + k)
                                        : load_xn4(p, t, xoff + k, D4, false);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    float a = acc[rr][t];
                    a = fmaf(q0[rr], x.x, a);
                    a = fmaf(q1[rr], x.y, a);
                    a = fmaf(q2[rr], x.z, a);
                    a = fmaf(q3[rr], x.w, a);
                    acc[rr][t] = a;
                }
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = acc[rr][t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_part[rr][w_loc][t] = v;
        }
    }
    __syncthreads();
    if (w_loc < R && lane < TB) {
        const int r = r0 + w_loc;
        if (r < nrows) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < DOWN_WPR; ++k) v += s_part[w_loc][k][lane];
            if (r < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[lane][r] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[lane][r - p.lr] = v;
            }
        }
    }
}

// Native single-launch 9..16-token down projection: two compile-time <=8-token passes at R=3 rows/CTA (87 CTAs vs 130
// at R=2) so w_down (~2.2 MiB) hits the 36 MiB L2 on pass 2 while cutting xn L2 read traffic by 1.5x and holding
// 0 B local stack across all TB=9..16 (bitwise identical to hc8_down_kernel for every row and token).
template <int TB, int R, bool FastXn, int MinBlk>
__global__ void __launch_bounds__(DOWN_THREADS, MinBlk) hc8_down_wide_kernel(Hc8Gr p) {
    static_assert(TB > 8 && TB <= 16, "hc8_down_wide_kernel handles 9..16 tokens");
    __shared__ float s_part[R][DOWN_WPR][8];
    const int tid = threadIdx.x, w_loc = tid >> 5, lane = tid & 31;
    const int D = p.n * p.hc, nrows = p.lr + p.ninj;
    const int r0 = blockIdx.x * R;
    const uint4* qw[R];
    const uint16_t* sr[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const int r = min(r0 + rr, nrows - 1);
        qw[rr] = reinterpret_cast<const uint4*>(r < p.lr ? (p.qd + (size_t) r * D) : (p.qi + (size_t) (r - p.lr) * D));
        sr[rr] = r < p.lr ? (p.sd + (size_t) r * p.sd_row) : (p.si + (size_t) (r - p.lr) * p.si_row);
    }

    const int D4 = D >> 2, D16 = D >> 4;
    const int chunk = (D16 + DOWN_WPR - 1) / DOWN_WPR;
    const int j0 = w_loc * chunk;
    const int j1 = min(D16, j0 + chunk);
    const float4* const xn4 = FastXn ? reinterpret_cast<const float4*>(p.xn) : nullptr;

    auto run_pass = [&]<int T0, int TN>() {
        float acc[R][TN];
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
#pragma unroll
            for (int t = 0; t < TN; ++t) acc[rr][t] = 0.0f;

        for (int j = j0 + lane; j < j1; j += 32) {
            uint4 wv[R];
            float sc[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                wv[rr] = __ldg(qw[rr] + j);
                sc[rr] = f16f(__ldg(sr[rr] + (j >> 1)));
            }
            const int xoff = j << 2;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float q0[R], q1[R], q2[R], q3[R];
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const uint32_t wk = (k == 0) ? wv[rr].x : (k == 1) ? wv[rr].y : (k == 2) ? wv[rr].z : wv[rr].w;
                    const float s = sc[rr];
                    q0[rr] = s8(wk, 0) * s; q1[rr] = s8(wk, 1) * s; q2[rr] = s8(wk, 2) * s; q3[rr] = s8(wk, 3) * s;
                }
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    const float4 x = FastXn ? __ldg(xn4 + (size_t) (T0 + t) * D4 + xoff + k)
                                            : load_xn4(p, T0 + t, xoff + k, D4, false);
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        float a = acc[rr][t];
                        a = fmaf(q0[rr], x.x, a);
                        a = fmaf(q1[rr], x.y, a);
                        a = fmaf(q2[rr], x.z, a);
                        a = fmaf(q3[rr], x.w, a);
                        acc[rr][t] = a;
                    }
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                float v = acc[rr][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) s_part[rr][w_loc][t] = v;
            }
        }
        __syncthreads();
        if (w_loc < R && lane < TN) {
            const int r = r0 + w_loc;
            if (r < nrows) {
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < DOWN_WPR; ++k) v += s_part[w_loc][k][lane];
                if (r < p.lr) {
                    const float x = v / (float) p.hc;
                    p.lo[T0 + lane][r] = x / (1.0f + expf(-x));
                } else {
                    p.inj_out[T0 + lane][r - p.lr] = v;
                }
            }
        }
    };
    run_pass.template operator()<0, 8>();
    __syncthreads();
    run_pass.template operator()<8, TB - 8>();
}

// 8-lane sub-warp per column d (4 contiguous columns per warp -> 1024-byte coalesced w_up reads).
// Each lane handles whole 32-element scale groups (2 uint4 loads, 1 f16 scale), with stride-9 float4 padding in slo4
// so all 8 lanes hit distinct shared-memory bank quads (zero bank conflicts).
template <int TB>
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) {
    extern __shared__ __align__(16) float4 slo4[];   // [TB][ng * 9]
    constexpr int COLS_CTA = UP_WARPS * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, lane8 = lane & 7;
    const int lr = p.lr, lr4 = lr >> 2, ng = lr >> 5;
    const int stride_t = ng * 9;

#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float* lo_t = p.lo[t];
        float4* dst = slo4 + t * stride_t;
        if ((reinterpret_cast<uintptr_t>(lo_t) & 15u) == 0) {
            const float4* src = reinterpret_cast<const float4*>(lo_t);
            for (int i = tid; i < lr4; i += UP_THREADS) {
                const int g = i >> 3, k = i & 7;
                dst[g * 9 + k] = __ldg(src + i);
            }
        } else {
            for (int i = tid; i < lr4; i += UP_THREADS) {
                const int g = i >> 3, k = i & 7;
                const int off = i << 2;
                dst[g * 9 + k] = make_float4(__ldg(lo_t + off + 0), __ldg(lo_t + off + 1),
                                             __ldg(lo_t + off + 2), __ldg(lo_t + off + 3));
            }
        }
    }
    __syncthreads();

    const int d = blockIdx.x * COLS_CTA + warp * 4 + sub;
    if (d >= p.n) return;

    constexpr int NB = (TB + 7) / 8;
    const int D = p.n * p.hc;
    float mix_t[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) mix_t[b] = 0.0f;

#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c >= p.hc) break;
        const size_t row = (size_t) c * p.n + d;
        const uint4* qr = reinterpret_cast<const uint4*>(p.qu + row * lr);
        const uint16_t* sr = p.su + row * p.su_row;

        float acc[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

        for (int g = lane8; g < ng; g += 8) {
            const uint4 wa = __ldg(qr + 2 * g + 0);
            const uint4 wb = __ldg(qr + 2 * g + 1);
            const float sc = f16f(__ldg(sr + g));
            const int goff = g * 9;
            auto accum_u32 = [&](uint32_t wk, int k) {
                const float q0 = s8(wk, 0) * sc, q1 = s8(wk, 1) * sc, q2 = s8(wk, 2) * sc, q3 = s8(wk, 3) * sc;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float4 l = slo4[t * stride_t + goff + k];
                    float a = acc[t];
                    a = fmaf(q0, l.x, a);
                    a = fmaf(q1, l.y, a);
                    a = fmaf(q2, l.z, a);
                    a = fmaf(q3, l.w, a);
                    acc[t] = a;
                }
            };
            accum_u32(wa.x, 0); accum_u32(wa.y, 1); accum_u32(wa.z, 2); accum_u32(wa.w, 3);
            accum_u32(wb.x, 4); accum_u32(wb.y, 5); accum_u32(wb.z, 6); accum_u32(wb.w, 7);
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float my_dot = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t = 8 * b + k;
                if (t < TB) {
                    float v = acc[t];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    if (lane8 == k) my_dot = v;
                }
            }
            const int tok = 8 * b + lane8;
            if (tok < TB) {
                const float xni = p.xn != nullptr
                    ? __ldg(p.xn + (size_t) tok * D + row)
                    : (src_of(p, tok)[row] * __ldg(p.w_norm + row)) * p.rs[tok][c];
                mix_t[b] = fmaf(xni, 1.0f / (1.0f + expf(-my_dot)), mix_t[b]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int tok = 8 * b + lane8;
        if (tok < TB) {
            p.mixed[tok][d] = mix_t[b] / (float) p.hc;
        }
    }
}

// 32-column (8-warp) variant of hc8_up_kernel for Half-0 / output_hc reads where mixed is immediately quantized to
// block_q8_1: preserves the exact 8-lane sub-warp dot accumulation (bitwise identical mixed), stages the 32 columns per
// token in conflict-free padded smix[TB][33], writes coalesced 32-lane mixed rows, and quantizes 1 block_q8_1 per token
// inline without a separate native_quantize_q8_1 launch or global-memory round-trip.
template <int TB, bool IEEE_Q8 = false>
__global__ void __launch_bounds__(UP_Q8_THREADS) hc8_up_q8_kernel(Hc8Gr p) {
    extern __shared__ __align__(16) float4 slo4[];   // [TB][ng * 9]
    __shared__ float smix[TB][33];
    constexpr int COLS_CTA = UP_Q8_WARPS * 4;        // 32 == G8
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, lane8 = lane & 7;
    const int lr = p.lr, lr4 = lr >> 2, ng = lr >> 5;
    const int stride_t = ng * 9;

#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float* lo_t = p.lo[t];
        float4* dst = slo4 + t * stride_t;
        if ((reinterpret_cast<uintptr_t>(lo_t) & 15u) == 0) {
            const float4* src = reinterpret_cast<const float4*>(lo_t);
            for (int i = tid; i < lr4; i += UP_Q8_THREADS) {
                const int g = i >> 3, k = i & 7;
                dst[g * 9 + k] = __ldg(src + i);
            }
        } else {
            for (int i = tid; i < lr4; i += UP_Q8_THREADS) {
                const int g = i >> 3, k = i & 7;
                const int off = i << 2;
                dst[g * 9 + k] = make_float4(__ldg(lo_t + off + 0), __ldg(lo_t + off + 1),
                                             __ldg(lo_t + off + 2), __ldg(lo_t + off + 3));
            }
        }
    }
    __syncthreads();

    const int col_local = warp * 4 + sub;
    const int d0 = (int) blockIdx.x * COLS_CTA;
    const int d = d0 + col_local;
    constexpr int NB = (TB + 7) / 8;
    const int D = p.n * p.hc;
    float mix_t[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) mix_t[b] = 0.0f;

#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c >= p.hc) break;
        const size_t row = (size_t) c * p.n + d;
        const uint4* qr = reinterpret_cast<const uint4*>(p.qu + row * lr);
        const uint16_t* sr = p.su + row * p.su_row;

        float acc[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

        for (int g = lane8; g < ng; g += 8) {
            const uint4 wa = __ldg(qr + 2 * g + 0);
            const uint4 wb = __ldg(qr + 2 * g + 1);
            const float sc = f16f(__ldg(sr + g));
            const int goff = g * 9;
            auto accum_u32 = [&](uint32_t wk, int k) {
                const float q0 = s8(wk, 0) * sc, q1 = s8(wk, 1) * sc, q2 = s8(wk, 2) * sc, q3 = s8(wk, 3) * sc;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float4 l = slo4[t * stride_t + goff + k];
                    float a = acc[t];
                    a = fmaf(q0, l.x, a);
                    a = fmaf(q1, l.y, a);
                    a = fmaf(q2, l.z, a);
                    a = fmaf(q3, l.w, a);
                    acc[t] = a;
                }
            };
            accum_u32(wa.x, 0); accum_u32(wa.y, 1); accum_u32(wa.z, 2); accum_u32(wa.w, 3);
            accum_u32(wb.x, 4); accum_u32(wb.y, 5); accum_u32(wb.z, 6); accum_u32(wb.w, 7);
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float my_dot = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t = 8 * b + k;
                if (t < TB) {
                    float v = acc[t];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    if (lane8 == k) my_dot = v;
                }
            }
            const int tok = 8 * b + lane8;
            if (tok < TB) {
                const float xni = p.xn != nullptr
                    ? __ldg(p.xn + (size_t) tok * D + row)
                    : (src_of(p, tok)[row] * __ldg(p.w_norm + row)) * p.rs[tok][c];
                mix_t[b] = fmaf(xni, 1.0f / (1.0f + expf(-my_dot)), mix_t[b]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int tok = 8 * b + lane8;
        if (tok < TB) {
            smix[tok][col_local] = mix_t[b] / (float) p.hc;
        }
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int tok = 8 * b + warp;
        if (tok < TB) {
            const float xi = smix[tok][lane];
            p.mixed[tok][d0 + lane] = xi;
            if constexpr (IEEE_Q8) hc8_q8_1_store_ieee(xi, p.xq[tok], (int) blockIdx.x, lane);
            else hc8_q8_1_store_native(xi, p.xq[tok], (int) blockIdx.x, lane);
        }
    }
}

// Native single-launch 9..16-token up projection: eliminates 152 KiB unrolled SASS I-cache thrashing via
// `#pragma unroll 1` over `lo` staging and `c` stream loops, and pairs (c0, c0+1) on the lr==256 (ng==8) hot path to
// read each weight row once and halve slo4 LDS.128 traffic across 2 register passes ([0,8) + [8,TB)) with 0 B stack.
template <int TB, int THREADS>
__device__ __forceinline__ void hc8_up_wide_body(const Hc8Gr& p, float4* slo4, int d, int lane8, float (&mix_t)[2]) {
    const int tid = threadIdx.x;
    const int lr = p.lr, lr4 = lr >> 2, ng = lr >> 5;
    const int stride_t = ng * 9;
    const int D = p.n * p.hc;

#pragma unroll 1
    for (int t = 0; t < TB; ++t) {
        const float* lo_t = p.lo[t];
        float4* dst = slo4 + t * stride_t;
        if ((reinterpret_cast<uintptr_t>(lo_t) & 15u) == 0) {
            const float4* src = reinterpret_cast<const float4*>(lo_t);
            for (int i = tid; i < lr4; i += THREADS) {
                const int g = i >> 3, k = i & 7;
                dst[g * 9 + k] = __ldg(src + i);
            }
        } else {
            for (int i = tid; i < lr4; i += THREADS) {
                const int g = i >> 3, k = i & 7;
                const int off = i << 2;
                dst[g * 9 + k] = make_float4(__ldg(lo_t + off + 0), __ldg(lo_t + off + 1),
                                             __ldg(lo_t + off + 2), __ldg(lo_t + off + 3));
            }
        }
    }
    __syncthreads();

    mix_t[0] = 0.0f;
    mix_t[1] = 0.0f;
    if (d >= p.n) return;

    auto load_xni = [&](int tok, int c, size_t row) __attribute__((always_inline)) {
        return p.xn != nullptr ? __ldg(p.xn + (size_t) tok * D + row)
                               : (src_of(p, tok)[row] * __ldg(p.w_norm + row)) * p.rs[tok][c];
    };

    if (ng == 8 && (p.hc & 1) == 0) {
        const int goff = lane8 * 9;
#pragma unroll 1
        for (int c0 = 0; c0 < p.hc; c0 += 2) {
            const size_t row0 = (size_t) c0 * p.n + d;
            const size_t row1 = (size_t) (c0 + 1) * p.n + d;
            const uint4* qr0 = reinterpret_cast<const uint4*>(p.qu + row0 * lr);
            const uint4* qr1 = reinterpret_cast<const uint4*>(p.qu + row1 * lr);
            const uint4 wa0 = __ldg(qr0 + 2 * lane8 + 0), wb0 = __ldg(qr0 + 2 * lane8 + 1);
            const uint4 wa1 = __ldg(qr1 + 2 * lane8 + 0), wb1 = __ldg(qr1 + 2 * lane8 + 1);
            const float sc0 = f16f(__ldg(p.su + row0 * p.su_row + lane8));
            const float sc1 = f16f(__ldg(p.su + row1 * p.su_row + lane8));

            auto run_pair_pass = [&]<int B, int T0, int TN>() {
                float a0[TN], a1[TN];
#pragma unroll
                for (int t = 0; t < TN; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
                auto accum2 = [&](uint32_t wk0, uint32_t wk1, int k) {
                    const float p0 = s8(wk0, 0) * sc0, p1 = s8(wk0, 1) * sc0, p2 = s8(wk0, 2) * sc0, p3 = s8(wk0, 3) * sc0;
                    const float r0 = s8(wk1, 0) * sc1, r1 = s8(wk1, 1) * sc1, r2 = s8(wk1, 2) * sc1, r3 = s8(wk1, 3) * sc1;
#pragma unroll
                    for (int t = 0; t < TN; ++t) {
                        const float4 l = slo4[(T0 + t) * stride_t + goff + k];
                        float v0 = a0[t];
                        v0 = fmaf(p0, l.x, v0); v0 = fmaf(p1, l.y, v0); v0 = fmaf(p2, l.z, v0); v0 = fmaf(p3, l.w, v0);
                        a0[t] = v0;
                        float v1 = a1[t];
                        v1 = fmaf(r0, l.x, v1); v1 = fmaf(r1, l.y, v1); v1 = fmaf(r2, l.z, v1); v1 = fmaf(r3, l.w, v1);
                        a1[t] = v1;
                    }
                };
                accum2(wa0.x, wa1.x, 0); accum2(wa0.y, wa1.y, 1); accum2(wa0.z, wa1.z, 2); accum2(wa0.w, wa1.w, 3);
                accum2(wb0.x, wb1.x, 4); accum2(wb0.y, wb1.y, 5); accum2(wb0.z, wb1.z, 6); accum2(wb0.w, wb1.w, 7);
                float d0v = 0.0f, d1v = 0.0f;
#pragma unroll
                for (int k = 0; k < TN; ++k) {
                    float v0 = a0[k], v1 = a1[k];
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
                    if (lane8 == k) { d0v = v0; d1v = v1; }
                }
                const int tok = T0 + lane8;
                if (tok < TB) {
                    mix_t[B] = fmaf(load_xni(tok, c0, row0), 1.0f / (1.0f + expf(-d0v)), mix_t[B]);
                    mix_t[B] = fmaf(load_xni(tok, c0 + 1, row1), 1.0f / (1.0f + expf(-d1v)), mix_t[B]);
                }
            };
            run_pair_pass.template operator()<0, 0, 8>();
            run_pair_pass.template operator()<1, 8, TB - 8>();
        }
        return;
    }

#pragma unroll 1
    for (int c = 0; c < p.hc; ++c) {
        const size_t row = (size_t) c * p.n + d;
        const uint4* qr = reinterpret_cast<const uint4*>(p.qu + row * lr);
        const uint16_t* sr = p.su + row * p.su_row;
        auto run_gen_pass = [&]<int B, int T0, int TN>() {
            float acc[TN];
#pragma unroll
            for (int t = 0; t < TN; ++t) acc[t] = 0.0f;
            for (int g = lane8; g < ng; g += 8) {
                const uint4 wa = __ldg(qr + 2 * g + 0);
                const uint4 wb = __ldg(qr + 2 * g + 1);
                const float sc = f16f(__ldg(sr + g));
                const int goff = g * 9;
                auto accum_u32 = [&](uint32_t wk, int k) {
                    const float q0 = s8(wk, 0) * sc, q1 = s8(wk, 1) * sc, q2 = s8(wk, 2) * sc, q3 = s8(wk, 3) * sc;
#pragma unroll
                    for (int t = 0; t < TN; ++t) {
                        const float4 l = slo4[(T0 + t) * stride_t + goff + k];
                        float a = acc[t];
                        a = fmaf(q0, l.x, a); a = fmaf(q1, l.y, a); a = fmaf(q2, l.z, a); a = fmaf(q3, l.w, a);
                        acc[t] = a;
                    }
                };
                accum_u32(wa.x, 0); accum_u32(wa.y, 1); accum_u32(wa.z, 2); accum_u32(wa.w, 3);
                accum_u32(wb.x, 4); accum_u32(wb.y, 5); accum_u32(wb.z, 6); accum_u32(wb.w, 7);
            }
            float my_dot = 0.0f;
#pragma unroll
            for (int k = 0; k < TN; ++k) {
                float v = acc[k];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane8 == k) my_dot = v;
            }
            const int tok = T0 + lane8;
            if (tok < TB) {
                mix_t[B] = fmaf(load_xni(tok, c, row), 1.0f / (1.0f + expf(-my_dot)), mix_t[B]);
            }
        };
        run_gen_pass.template operator()<0, 0, 8>();
        run_gen_pass.template operator()<1, 8, TB - 8>();
    }
}

template <int TB>
__global__ void __launch_bounds__(UP_THREADS, 2) hc8_up_wide_kernel(Hc8Gr p) {
    extern __shared__ __align__(16) float4 slo4[];
    constexpr int COLS_CTA = UP_WARPS * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, lane8 = lane & 7;
    const int d = (int) blockIdx.x * COLS_CTA + warp * 4 + sub;
    float mix_t[2];
    hc8_up_wide_body<TB, UP_THREADS>(p, slo4, d, lane8, mix_t);
    if (d >= p.n) return;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int tok = 8 * b + lane8;
        if (tok < TB) p.mixed[tok][d] = mix_t[b] / (float) p.hc;
    }
}

template <int TB, bool IEEE_Q8 = false>
__global__ void __launch_bounds__(UP_Q8_THREADS, 2) hc8_up_q8_wide_kernel(Hc8Gr p) {
    extern __shared__ __align__(16) float4 slo4[];
    __shared__ float smix[TB][33];
    constexpr int COLS_CTA = UP_Q8_WARPS * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, lane8 = lane & 7;
    const int col_local = warp * 4 + sub;
    const int d0 = (int) blockIdx.x * COLS_CTA;
    const int d = d0 + col_local;
    float mix_t[2];
    hc8_up_wide_body<TB, UP_Q8_THREADS>(p, slo4, d, lane8, mix_t);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int tok = 8 * b + lane8;
        if (tok < TB) smix[tok][col_local] = mix_t[b] / (float) p.hc;
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int tok = 8 * b + warp;
        if (tok < TB) {
            const float xi = smix[tok][lane];
            p.mixed[tok][d0 + lane] = xi;
            if constexpr (IEEE_Q8) hc8_q8_1_store_ieee(xi, p.xq[tok], (int) blockIdx.x, lane);
            else hc8_q8_1_store_native(xi, p.xq[tok], (int) blockIdx.x, lane);
        }
    }
}

// Generic fallback for non-32-aligned lr (rare synthetic geometries)
__global__ void __launch_bounds__(256) hc8_up_generic_kernel(Hc8Gr p) {
    __shared__ __align__(16) float slo[MT * MAX_LR];
    const int lr = p.lr;
    for (int t = 0; t < p.T; ++t) {
        for (int i = threadIdx.x; i < lr; i += 256) slo[t * lr + i] = p.lo[t][i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + warp;
    if (d >= p.n) return;
    const int D = p.n * p.hc, nch = lr / 4;
    float mix_t = 0.0f;
    for (int c = 0; c < p.hc; ++c) {
        const size_t row = (size_t) c * p.n + d;
        const uint32_t* qr = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
        const uint16_t* sr = p.su + row * p.su_row;
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        for (int ch = lane; ch < nch; ch += 32) {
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
                    acc[t] = fmaf(sc, v, acc[t]);
                }
            }
        }
        float my_dot = 0.0f;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v = acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == t) my_dot = v;
            }
        }
        if (lane < p.T) {
            const float xni = p.xn != nullptr
                ? __ldg(p.xn + (size_t) lane * D + row)
                : (src_of(p, lane)[row] * __ldg(p.w_norm + row)) * p.rs[lane][c];
            mix_t = fmaf(xni, 1.0f / (1.0f + expf(-my_dot)), mix_t);
        }
    }
    if (lane < p.T) p.mixed[lane][d] = mix_t / (float) p.hc;
}

template <int TB>
void launch_hc8_down_up(const Hc8Gr& p, cudaStream_t st) {
    const int nrows = p.lr + p.ninj;
    const bool fast_xn = p.xn != nullptr && ((reinterpret_cast<uintptr_t>(p.xn) & 15u) == 0);
    if constexpr (TB <= 8) {
        constexpr int R = (TB >= 4) ? 3 : 2;
        constexpr int kMinFast = (TB == 6) ? 4 : 1;
        if (fast_xn) {
            hc8_down_kernel<TB, R, true, kMinFast><<<(unsigned) ((nrows + R - 1) / R), DOWN_THREADS, 0, st>>>(p);
        } else {
            hc8_down_kernel<TB, R, false, 1><<<(unsigned) ((nrows + R - 1) / R), DOWN_THREADS, 0, st>>>(p);
        }
        if (p.lr % G8 == 0) {
            const size_t up_smem = (size_t) TB * (size_t) (p.lr / G8) * 9 * sizeof(float4);
            if (p.write_q8) {
                const unsigned grid = (unsigned) (p.n / (UP_Q8_WARPS * 4));
                if (p.write_q8_ieee) hc8_up_q8_kernel<TB, true><<<grid, UP_Q8_THREADS, up_smem, st>>>(p);
                else hc8_up_q8_kernel<TB, false><<<grid, UP_Q8_THREADS, up_smem, st>>>(p);
            } else {
                hc8_up_kernel<TB><<<(unsigned) ((p.n + UP_WARPS * 4 - 1) / (UP_WARPS * 4)), UP_THREADS, up_smem, st>>>(p);
            }
        } else {
            hc8_up_generic_kernel<<<(unsigned) ((p.n + 7) / 8), 256, 0, st>>>(p);
            if (p.write_q8) {
                for (int t = 0; t < TB; ++t) {
                    if (p.write_q8_ieee) quantize_q8_1_rows(p.mixed[t], 1, p.n, p.xq[t], st);
                    else native_quantize_q8_1(p.mixed[t], p.xq[t], p.n, 1, st);
                }
            }
        }
    } else {
        constexpr int R = 3;
        if (fast_xn) {
            hc8_down_wide_kernel<TB, R, true, 3><<<(unsigned) ((nrows + R - 1) / R), DOWN_THREADS, 0, st>>>(p);
        } else {
            hc8_down_wide_kernel<TB, R, false, 2><<<(unsigned) ((nrows + R - 1) / R), DOWN_THREADS, 0, st>>>(p);
        }
        if (p.lr % G8 == 0) {
            const size_t up_smem = (size_t) TB * (size_t) (p.lr / G8) * 9 * sizeof(float4);
            if (p.write_q8) {
                const unsigned grid = (unsigned) (p.n / (UP_Q8_WARPS * 4));
                if (p.write_q8_ieee) hc8_up_q8_wide_kernel<TB, true><<<grid, UP_Q8_THREADS, up_smem, st>>>(p);
                else hc8_up_q8_wide_kernel<TB, false><<<grid, UP_Q8_THREADS, up_smem, st>>>(p);
            } else {
                hc8_up_wide_kernel<TB><<<(unsigned) ((p.n + UP_WARPS * 4 - 1) / (UP_WARPS * 4)), UP_THREADS, up_smem, st>>>(p);
            }
        } else {
            hc8_up_generic_kernel<<<(unsigned) ((p.n + 7) / 8), 256, 0, st>>>(p);
            if (p.write_q8) {
                for (int t = 0; t < TB; ++t) {
                    if (p.write_q8_ieee) quantize_q8_1_rows(p.mixed[t], 1, p.n, p.xq[t], st);
                    else native_quantize_q8_1(p.mixed[t], p.xq[t], p.n, 1, st);
                }
            }
        }
    }
}

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream, float* xn_scratch) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd{}, vu{}, vi{};
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned || (inj && vi.owned)) {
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
    bool any_xq = false;
    bool uniform_xq = true;
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        any_xq = any_xq || (x.xq != nullptr);
        if (((x.xq != nullptr) != (a[0].xq != nullptr)) || (x.xq != nullptr && x.xq_ieee != a[0].xq_ieee)) {
            uniform_xq = false;
        }
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
        p.xq[t] = reinterpret_cast<Hc8Q81Block*>(x.xq);
    }
    p.xn = xn_scratch;
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply;
    p.write_q8 = uniform_xq && (a[0].xq != nullptr);
    p.write_q8_ieee = p.write_q8 && a[0].xq_ieee;
    p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    hc8_norm_kernel<<<dim3((unsigned) hc, (unsigned) n_tok), NORM_THREADS, 0, st>>>(p);
    switch (n_tok) {
        case 1: launch_hc8_down_up<1>(p, st); break;
        case 2: launch_hc8_down_up<2>(p, st); break;
        case 3: launch_hc8_down_up<3>(p, st); break;
        case 4: launch_hc8_down_up<4>(p, st); break;
        case 5: launch_hc8_down_up<5>(p, st); break;
        case 6: launch_hc8_down_up<6>(p, st); break;
        case 7: launch_hc8_down_up<7>(p, st); break;
        case 8: launch_hc8_down_up<8>(p, st); break;
        case 9: launch_hc8_down_up<9>(p, st); break;
        case 10: launch_hc8_down_up<10>(p, st); break;
        case 11: launch_hc8_down_up<11>(p, st); break;
        case 12: launch_hc8_down_up<12>(p, st); break;
        case 13: launch_hc8_down_up<13>(p, st); break;
        case 14: launch_hc8_down_up<14>(p, st); break;
        case 15: launch_hc8_down_up<15>(p, st); break;
        case 16: launch_hc8_down_up<16>(p, st); break;
        default: break;
    }
    if (any_xq && !uniform_xq) {
        // Heterogeneous per-token q8_1 requests stay on the 8-bit path (never fall back to BF16 kernels on owned
        // 8-bit copies) by disabling inline quantization and quantizing each requested token afterwards.
        for (int t = 0; t < n_tok; ++t) {
            if (a[t].xq != nullptr) {
                if (a[t].xq_ieee) quantize_q8_1_rows(a[t].mixed, 1, p.n, a[t].xq, st);
                else native_quantize_q8_1(a[t].mixed, a[t].xq, p.n, 1, st);
            }
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
