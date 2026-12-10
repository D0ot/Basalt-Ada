// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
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
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/pdl.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
template <int ITEMS, int TOPK = 10>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    pdl_wait();
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * (ITEMS * 32); ids += (size_t) blockIdx.x * TOPK; weights += (size_t) blockIdx.x * TOPK;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < TOPK; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < TOPK) weights[lane] = selected * inverse_selected_sum;
}
// Multi-token router softmax + top-K packing up to 8 tokens (1 warp per token) into a single CTA instead of launching
// n_tok 256-thread __launch_bounds__(256, 1) CTAs with 7/8 idle warps; preserves the exact per-lane float arithmetic
// and warp butterfly reductions of `route<ITEMS, TOPK>` so every token's ids and weights are bit-identical.
constexpr unsigned kRouteWarpsPerCta = 8;
template <int ITEMS, int TOPK = 10>
#if BASALT_CUDA_CC >= 90
__launch_bounds__(256, 8)
#else
__launch_bounds__(256, 2)
#endif
__global__ void route_warps(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    pdl_wait();
    pdl_launch_dependents();
    const int tok = (int) (blockIdx.x * blockDim.y + threadIdx.y);
    if (tok >= n_tok) return;
    logits += (size_t) tok * (ITEMS * 32);
    ids += (size_t) tok * TOPK;
    weights += (size_t) tok * TOPK;
    const int lane = threadIdx.x;
    float values[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < TOPK; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < TOPK) weights[lane] = selected * inverse_selected_sum;
}
// The residency-biased router: the weights are `route`'s, the selection ranks the resident experts' probabilities times
// `boost`. One warp a token.
template <int ITEMS, int TOPK = 10>
__launch_bounds__(32, 1)
__global__ void route_prior(const float* __restrict__ logits, ResidentTabs held, float boost, int32_t* __restrict__ ids,
                            float* __restrict__ weights, unsigned long long* counts) {
    pdl_wait();
    logits += (size_t) blockIdx.x * (ITEMS * 32); ids += (size_t) blockIdx.x * TOPK; weights += (size_t) blockIdx.x * TOPK;
    const int lane = threadIdx.x;
    float values[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    float score[ITEMS];
    uint32_t resident = 0;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        const bool in = held.held(lane + i * 32);
        resident |= (uint32_t) in << i;
        score[i] = in ? values[i] * boost : values[i];
    }
    // the k-th largest probability of the unbiased router, to count the picks the bias changed
    float tenth = 0.0f;
    if (counts != nullptr) {
        float u[ITEMS];
#pragma unroll
        for (int i = 0; i < ITEMS; ++i) u[i] = values[i];
        for (int rank = 0; rank < TOPK; ++rank) {
            float best = u[0];
#pragma unroll
            for (int i = 1; i < ITEMS; ++i) best = max(best, u[i]);
            best = warp_max(best);
            tenth = best;
            int hit = ITEMS;
#pragma unroll
            for (int i = ITEMS - 1; i >= 0; --i) if (u[i] == best) hit = i;
            const unsigned lanes = __ballot_sync(0xffffffffu, hit < ITEMS);
            if (lane == __ffs(lanes) - 1) {
#pragma unroll
                for (int i = 0; i < ITEMS; ++i) if (i == hit) u[i] = -INFINITY;
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int selected_res = 0;
    for (int rank = 0; rank < TOPK; ++rank) {
        float best = score[0], prob = values[0];
        int expert = lane, in = (int) (resident & 1u);
#pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            if (score[i] > best) { best = score[i]; prob = values[i]; expert = lane + i * 32; in = (int) (resident >> i & 1u); }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const float other_prob = __shfl_xor_sync(0xffffffffu, prob, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            const int other_in = __shfl_xor_sync(0xffffffffu, in, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; prob = other_prob; expert = other_id; in = other_in; }
        }
        if ((expert & 31) == lane) {
            score[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += prob;
        }
        if (rank == lane) { selected = prob; selected_res = in; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < TOPK) weights[lane] = selected * inverse_selected_sum;
    if (counts != nullptr) {
        const unsigned changed = __ballot_sync(0xffffffffu, lane < TOPK && selected < tenth);
        const unsigned outside = __ballot_sync(0xffffffffu, lane < TOPK && selected_res == 0);
        if (lane == 0) {
            atomicAdd(&counts[3], (unsigned long long) TOPK);
            atomicAdd(&counts[4], (unsigned long long) __popc(changed));
            atomicAdd(&counts[5], (unsigned long long) __popc(outside));
        }
    }
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<16><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream, int n_expert, int k) {
    if (!stream || n_tok < 1 || (n_expert != 512 && n_expert != 256) || (k != 10 && k != 8) ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) || !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,256|512]/[n,8|10] buffers");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned warps_cta = (unsigned) n_tok < kRouteWarpsPerCta ? (unsigned) n_tok : kRouteWarpsPerCta;
    const dim3 grid(((unsigned) n_tok + warps_cta - 1u) / warps_cta);
    const dim3 block(32u, warps_cta);
    if (n_expert == 256 && k == 8)
        launch_pdl(route_warps<8, 8>, grid, block, 0, st, logits, ids, weights, n_tok);
    else if (n_expert == 256)
        launch_pdl(route_warps<8, 10>, grid, block, 0, st, logits, ids, weights, n_tok);
    else if (k == 8)
        launch_pdl(route_warps<16, 8>, grid, block, 0, st, logits, ids, weights, n_tok);
    else
        launch_pdl(route_warps<16, 10>, grid, block, 0, st, logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream, int n_expert, int k) {
    if (!stream || n_tok < 1 || (n_expert != 512 && n_expert != 256) || (k != 10 && k != 8) ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) || !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("route prior requires a stream and aligned [n,256|512]/[n,8|10] buffers");
    auto st = static_cast<cudaStream_t>(stream);
    const float boost = std::exp(lambda);
    if (n_expert == 256 && k == 8)
        launch_pdl(route_prior<8, 8>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    else if (n_expert == 256)
        launch_pdl(route_prior<8, 10>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    else if (k == 8)
        launch_pdl(route_prior<16, 8>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    else
        launch_pdl(route_prior<16, 10>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

namespace {
// 1 CTA (128 threads = 4 warps) per expert row -> 256 CTAs across all SMs in a single resident wave on sm_89.
// Issues both 128-bit weight loads up front (reading the 1 MiB BF16 router matrix ONCE across all n_tok=1..8 tokens),
// keeps x[n_tok, 2048] (<= 64 KiB) in the 128 KiB L1 cache via float4 __ldg, and uses fixed per-token reduction order
// so every token's logit is bit-identical regardless of window width T=1..8.
template <int NT>
__launch_bounds__(128, NT <= 8 ? 8 : 4)
__global__ void router_bf16_256_gemv_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
                                                  float* __restrict__ logits, int n_tok) {
    pdl_wait();
    __shared__ float partials[NT][4];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = (int) blockIdx.x;

    const uint4* we = reinterpret_cast<const uint4*>(w_bf16 + (size_t) e * 2048);
    const uint4 wb0 = __ldg(we + tid);
    const uint4 wb1 = __ldg(we + tid + 128);

    const float2 f00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb0.x));
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb0.y));
    const float2 f02 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb0.z));
    const float2 f03 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb0.w));
    const float2 f10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb1.x));
    const float2 f11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb1.y));
    const float2 f12 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb1.z));
    const float2 f13 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb1.w));

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < n_tok) {
            const float4* xt4 = reinterpret_cast<const float4*>(x + (size_t) t * 2048);
            const float4 x00 = __ldg(xt4 + tid * 2);
            const float4 x01 = __ldg(xt4 + tid * 2 + 1);
            const float4 x10 = __ldg(xt4 + (tid + 128) * 2);
            const float4 x11 = __ldg(xt4 + (tid + 128) * 2 + 1);
            acc[t] = fmaf(f00.x, x00.x, acc[t]);
            acc[t] = fmaf(f00.y, x00.y, acc[t]);
            acc[t] = fmaf(f01.x, x00.z, acc[t]);
            acc[t] = fmaf(f01.y, x00.w, acc[t]);
            acc[t] = fmaf(f02.x, x01.x, acc[t]);
            acc[t] = fmaf(f02.y, x01.y, acc[t]);
            acc[t] = fmaf(f03.x, x01.z, acc[t]);
            acc[t] = fmaf(f03.y, x01.w, acc[t]);
            acc[t] = fmaf(f10.x, x10.x, acc[t]);
            acc[t] = fmaf(f10.y, x10.y, acc[t]);
            acc[t] = fmaf(f11.x, x10.z, acc[t]);
            acc[t] = fmaf(f11.y, x10.w, acc[t]);
            acc[t] = fmaf(f12.x, x11.x, acc[t]);
            acc[t] = fmaf(f12.y, x11.y, acc[t]);
            acc[t] = fmaf(f13.x, x11.z, acc[t]);
            acc[t] = fmaf(f13.y, x11.w, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < n_tok) {
            const float wsum = warp_sum(acc[t]);
            if (lane == 0) partials[t][warp] = wsum;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < NT && lane < n_tok) {
        const float sum = ((partials[lane][0] + partials[lane][1]) + partials[lane][2]) + partials[lane][3];
        logits[(size_t) lane * 256 + e] = sum;
    }
}
}  // namespace

void fused_router_bf16_256_top8_multi(const float* x, const uint16_t* w_bf16, float* logits,
                                      int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !x || !w_bf16 || !logits || !ids || !weights ||
        (((uintptr_t) x | (uintptr_t) w_bf16) & 15u) != 0 || !valid(logits, (size_t) n_tok * 256 * 4) ||
        !valid(ids, (size_t) n_tok * 8 * 4) || !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("fused_router_bf16_256_top8_multi: invalid arguments or alignment");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    for (int t0 = 0; t0 < n_tok; t0 += 16) {
        const int nc = n_tok - t0 < 16 ? n_tok - t0 : 16;
        const float* xt = x + (size_t) t0 * 2048;
        float* lt = logits + (size_t) t0 * 256;
        if (nc == 1)
            launch_pdl(router_bf16_256_gemv_multi_kernel<1>, dim3(256u), dim3(128u), 0, st, xt, w_bf16, lt, 1);
        else if (nc == 2)
            launch_pdl(router_bf16_256_gemv_multi_kernel<2>, dim3(256u), dim3(128u), 0, st, xt, w_bf16, lt, 2);
        else if (nc <= 4)
            launch_pdl(router_bf16_256_gemv_multi_kernel<4>, dim3(256u), dim3(128u), 0, st, xt, w_bf16, lt, nc);
        else if (nc <= 8)
            launch_pdl(router_bf16_256_gemv_multi_kernel<8>, dim3(256u), dim3(128u), 0, st, xt, w_bf16, lt, nc);
        else
            launch_pdl(router_bf16_256_gemv_multi_kernel<16>, dim3(256u), dim3(128u), 0, st, xt, w_bf16, lt, nc);
    }
    const unsigned warps_cta = (unsigned) n_tok < kRouteWarpsPerCta ? (unsigned) n_tok : kRouteWarpsPerCta;
    launch_pdl(route_warps<8, 8>, dim3(((unsigned) n_tok + warps_cta - 1u) / warps_cta), dim3(32u, warps_cta), 0, st,
               logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
