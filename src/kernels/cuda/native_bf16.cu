#include <atomic>
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/platform/env.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    pdl_wait();
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) partials[t] = 0.0f;
        __syncthreads();
    }
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 16 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_multi_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_tok) {
    pdl_wait();
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
        __syncthreads();
    }
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k < n_tok) {
                const float2 input = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// Multi-output-row variant for 9..16 activation rows: shares each activation load across NR output rows in registers
// (cutting x L1/L2 read traffic by NRx on wide 16-row windows where 16*n_in floats exceed SM L1 capacity) while keeping
// the exact BLOCK_SIZE pair stride, ordered FMAs, and warp/block reduction tree (bitwise identical to single-row).
template <int BLOCK_SIZE, int NR, int NT>
__global__ void __launch_bounds__(BLOCK_SIZE, 2) bf16_f32_mmvf_multi_nr_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok) {
    pdl_wait();
    const int t = threadIdx.x;
    const int r0 = (int) blockIdx.x * NR;
    constexpr int NW = BLOCK_SIZE / 32;
    __shared__ float partials[NR][NT][NW > 1 ? NW : 1];
    const uint32_t* w2[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = r0 + r < n_out ? r0 + r : n_out - 1;
        w2[r] = reinterpret_cast<const uint32_t*>(w + (size_t) row * n_in);
    }
    float acc[NR][NT];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float bw0[NR], bw1[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint32_t weight = __ldg(w2[r] + pair);
            bw0[r] = f32_from_bf16((uint16_t) weight);
            bw1[r] = f32_from_bf16((uint16_t) (weight >> 16));
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[r][k] = __fmaf_rn(bw0[r], input.x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(bw1[r], input.y, acc[r][k]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (NW > 1) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < NR; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t >> 5] = acc[r][k];
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < NR; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float v = (t < NW) ? partials[r][k][t] : 0.0f;
                    v = mmvf_warp_sum(v);
                    if (t == 0 && r0 + r < n_out && k < n_tok) y[(size_t) k * ldy + r0 + r] = v;
                }
        }
    } else {
        if (t == 0)
#pragma unroll
            for (int r = 0; r < NR; ++r)
                if (r0 + r < n_out)
#pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) y[(size_t) k * ldy + r0 + r] = acc[r][k];
    }
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > 16 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..16 rows, even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
#define MMVF_M(N) case N: \
    if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, \
                               ldy, (int) n_in, n_tok); \
    else if (n_tok <= 8) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, \
                                    (int) n_in, n_tok); \
    else if (n_tok <= 12) launch_pdl(bf16_f32_mmvf_multi_nr_kernel<N, 2, 12>, dim3((unsigned) ((n_out + 1) / 2)), dim3(N), 0, st, x, ldx, w, y, ldy, \
                                     (int) n_in, (int) n_out, n_tok); \
    else if (n_out >= 184) launch_pdl(bf16_f32_mmvf_multi_nr_kernel<N, 4, 16>, dim3((unsigned) ((n_out + 3) / 4)), dim3(N), 0, st, x, ldx, w, y, ldy, \
                                      (int) n_in, (int) n_out, n_tok); \
    else launch_pdl(bf16_f32_mmvf_multi_nr_kernel<N, 2, 16>, dim3((unsigned) ((n_out + 1) / 2)), dim3(N), 0, st, x, ldx, w, y, ldy, \
                    (int) n_in, (int) n_out, n_tok); \
    break
    switch (mmvf_block_size(n_in)) {
        MMVF_M(32); MMVF_M(64); MMVF_M(96); MMVF_M(128);
        MMVF_M(160); MMVF_M(192); MMVF_M(224); MMVF_M(256);
    }
#undef MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define MMVF_CASE(N) case N: \
    launch_pdl(bf16_f32_mmvf_kernel<N>, dim3((unsigned) n_out), dim3(N), 0, st, x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        MMVF_CASE(32);
        MMVF_CASE(64);
        MMVF_CASE(96);
        MMVF_CASE(128);
        MMVF_CASE(160);
        MMVF_CASE(192);
        MMVF_CASE(224);
        MMVF_CASE(256);
    }
#undef MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 16 rows per launch
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = ncols - c0 < 16 ? ncols - c0 : 16;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

bool bf16_mma_enabled() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_bool("BASALT_BF16_MMA", false);
    });
    return latch.get();   // opt-in via BASALT_BF16_MMA=1 to preserve bitwise IEEE FP32 MMVF contract by default
}

namespace {

constexpr int kBf16MmaThreads = 128;   // 4 warps -> 64 output rows per CTA (m16 per warp)
constexpr int kBf16MmaBm = 64;
constexpr int kBf16MmaBk = 64;         // 4 x k16 MMA steps per stage
constexpr int kBf16MmaWs = kBf16MmaBk + 8;   // 72 BF16s (144 B = 9 x 16 B, bank-conflict-free)

struct alignas(16) Bf16MmaSmem {
    uint16_t w[2][kBf16MmaBm][kBf16MmaWs];   // 18,432 B double-buffered weight stage
    uint16_t x_hi[16][kBf16MmaWs];           //  2,304 B primary BF16 activation
    uint16_t x_lo[16][kBf16MmaWs];           //  2,304 B residual BF16 activation
};
static_assert(sizeof(Bf16MmaSmem) == 23040, "Bf16MmaSmem fits 2 CTAs/SM in default 48 KiB shared memory");

__device__ __forceinline__ void bf16_cp_async16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(src_gmem));
#else
    *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void bf16_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void bf16_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void split_f32_to_bf16x2(float f0, float f1, uint32_t& hi2, uint32_t& lo2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi2) : "f"(f1), "f"(f0));
    const float h0 = __uint_as_float((hi2 & 0xffffu) << 16);
    const float h1 = __uint_as_float(hi2 & 0xffff0000u);
    const float r0 = ((hi2 & 0x7f80u) != 0x7f80u) ? (f0 - h0) : 0.0f;
    const float r1 = ((hi2 & 0x7f800000u) != 0x7f800000u) ? (f1 - h1) : 0.0f;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo2) : "f"(r1), "f"(r0));
#else
    const uint16_t b0 = bf16_from_f32(f0), b1 = bf16_from_f32(f1);
    hi2 = (uint32_t) b0 | ((uint32_t) b1 << 16);
    const float r0 = ((b0 & 0x7f80u) != 0x7f80u) ? (f0 - f32_from_bf16(b0)) : 0.0f;
    const float r1 = ((b1 & 0x7f80u) != 0x7f80u) ? (f1 - f32_from_bf16(b1)) : 0.0f;
    lo2 = (uint32_t) bf16_from_f32(r0) | ((uint32_t) bf16_from_f32(r1) << 16);
#endif
}

__device__ __forceinline__ void mma_bf16_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

template <int NT_TILES>
__global__ void __launch_bounds__(kBf16MmaThreads, 2)
bf16_mma_fp32_cols_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y,
                          int n_in, int n_out, int n_tok) {
    pdl_wait();
    __shared__ Bf16MmaSmem sm;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g8 = lane >> 2;
    const int c4 = lane & 3;
    const int cta_r0 = (int) blockIdx.x * kBf16MmaBm;

    auto issue_w = [&](int k0, int buf) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = p * kBf16MmaThreads + tid;
            const int row = idx >> 3;
            const int col8 = (idx & 7) << 3;
            bf16_cp_async16(&sm.w[buf][row][col8], w + (size_t) (cta_r0 + row) * n_in + k0 + col8);
        }
    };

    float acc[NT_TILES][4];
#pragma unroll
    for (int nt = 0; nt < NT_TILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    const int n_tiles = n_in / kBf16MmaBk;
    issue_w(0, 0);
    bf16_cp_commit();

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int buf = kt & 1;
        const int k0 = kt * kBf16MmaBk;
        if (kt + 1 < n_tiles) {
            issue_w(k0 + kBf16MmaBk, buf ^ 1);
            bf16_cp_commit();
        }
        uint2 xh_r[NT_TILES], xl_r[NT_TILES];
#pragma unroll
        for (int p = 0; p < NT_TILES; ++p) {
            const int idx = p * kBf16MmaThreads + tid;
            const int trow = idx >> 4;
            const int col4 = (idx & 15) << 2;
            const float4 xv = (trow < n_tok)
                                  ? __ldg(reinterpret_cast<const float4*>(x + (size_t) trow * n_in + k0 + col4))
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t h01, l01, h23, l23;
            split_f32_to_bf16x2(xv.x, xv.y, h01, l01);
            split_f32_to_bf16x2(xv.z, xv.w, h23, l23);
            xh_r[p] = make_uint2(h01, h23);
            xl_r[p] = make_uint2(l01, l23);
        }
        if (kt + 1 < n_tiles) bf16_cp_wait<1>();
        else bf16_cp_wait<0>();
#pragma unroll
        for (int p = 0; p < NT_TILES; ++p) {
            const int idx = p * kBf16MmaThreads + tid;
            const int trow = idx >> 4;
            const int col4 = (idx & 15) << 2;
            *reinterpret_cast<uint2*>(&sm.x_hi[trow][col4]) = xh_r[p];
            *reinterpret_cast<uint2*>(&sm.x_lo[trow][col4]) = xl_r[p];
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ksub = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sm.w[buf][warp * 16 + g8][ksub + 2 * c4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sm.w[buf][warp * 16 + g8 + 8][ksub + 2 * c4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sm.w[buf][warp * 16 + g8][ksub + 2 * c4 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sm.w[buf][warp * 16 + g8 + 8][ksub + 2 * c4 + 8]);
#pragma unroll
            for (int nt = 0; nt < NT_TILES; ++nt) {
                const int b_row = nt * 8 + g8;
                const uint32_t blo0 = *reinterpret_cast<const uint32_t*>(&sm.x_lo[b_row][ksub + 2 * c4]);
                const uint32_t blo1 = *reinterpret_cast<const uint32_t*>(&sm.x_lo[b_row][ksub + 2 * c4 + 8]);
                const uint32_t bhi0 = *reinterpret_cast<const uint32_t*>(&sm.x_hi[b_row][ksub + 2 * c4]);
                const uint32_t bhi1 = *reinterpret_cast<const uint32_t*>(&sm.x_hi[b_row][ksub + 2 * c4 + 8]);
                mma_bf16_16816(acc[nt], a, blo0, blo1);
                mma_bf16_16816(acc[nt], a, bhi0, bhi1);
            }
        }
        __syncthreads();
    }

    float (*s_out)[68] = reinterpret_cast<float (*)[68]>(&sm.w[0][0][0]);
#pragma unroll
    for (int nt = 0; nt < NT_TILES; ++nt) {
        const int tok0 = nt * 8 + 2 * c4;
        const int lr0 = warp * 16 + g8;
        s_out[tok0][lr0] = acc[nt][0];
        s_out[tok0 + 1][lr0] = acc[nt][1];
        s_out[tok0][lr0 + 8] = acc[nt][2];
        s_out[tok0 + 1][lr0 + 8] = acc[nt][3];
    }
    __syncthreads();

    const int total_f4 = n_tok * (kBf16MmaBm / 4);
    for (int idx = tid; idx < total_f4; idx += kBf16MmaThreads) {
        const int tok = idx >> 4;
        const int col4 = (idx & 15) << 2;
        *reinterpret_cast<float4*>(y + (size_t) tok * n_out + cta_r0 + col4) =
            *reinterpret_cast<const float4*>(&s_out[tok][col4]);
    }
}

bool bf16_mma_device_ok() {
    static std::atomic<int> cc_major[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cached = cc_major[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        if (cudaDeviceGetAttribute(&cached, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cc_major[dev].store(cached, std::memory_order_relaxed);
    }
    return cached >= 8;
}

}  // namespace

bool bf16_mma_fp32_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                        void* stream, bool force_enable) {
    if ((!force_enable && !bf16_mma_enabled()) || ncols < 1 || n_in < 64 || (n_in & 63) != 0 || n_out < 64 || (n_out & 63) != 0 ||
        n_in > std::numeric_limits<int>::max() || n_out > std::numeric_limits<int>::max() ||
        x == nullptr || w == nullptr || y == nullptr ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y)) & 15u) != 0 ||
        !bf16_mma_device_ok()) {
        return false;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) (n_out / kBf16MmaBm));
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = ncols - c0 < 16 ? ncols - c0 : 16;
        const float* xc = x + (size_t) c0 * n_in;
        float* yc = y + (size_t) c0 * n_out;
        if (nc <= 8)
            launch_pdl(bf16_mma_fp32_cols_kernel<1>, grid, dim3(kBf16MmaThreads), 0, st, xc, w, yc, (int) n_in,
                       (int) n_out, nc);
        else
            launch_pdl(bf16_mma_fp32_cols_kernel<2>, grid, dim3(kBf16MmaThreads), 0, st, xc, w, yc, (int) n_in,
                       (int) n_out, nc);
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_mma_fp32_cols launch: ") + cudaGetErrorString(result));
    return true;
}

}  // namespace basalt::kernels
