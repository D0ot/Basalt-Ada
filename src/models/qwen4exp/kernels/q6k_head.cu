// src/models/qwen4exp/kernels/q6k_head.cu - see include/basalt/models/qwen4exp/kernels/q6k_head.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q6_K x q8_1 dot this repeats.
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int QK = 256, Q8K = 32, WARP = 32;
constexpr int VT = 4;      // virtual threads per lane: native_mmvq's four warps of one row
constexpr int WPB = 8;     // warps (rows in flight) per block

template <int BPR>
__device__ __forceinline__ constexpr int q6k_kb(int c) {
    if constexpr (BPR == 8) {
        constexpr int kb[8] = {0, 4, 1, 5, 2, 6, 3, 7};
        return kb[c];
    } else {
        constexpr int kb[10] = {0, 4, 8, 1, 5, 9, 2, 6, 3, 7};
        return kb[c];
    }
}
template <int BPR>
__device__ __forceinline__ constexpr int q6k_vt(int c) {
    if constexpr (BPR == 8) {
        constexpr int vt[8] = {0, 0, 1, 1, 2, 2, 3, 3};
        return vt[c];
    } else {
        constexpr int vt[10] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3};
        return vt[c];
    }
}

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// the 16-bit loads of native_mmvq's load_int_b2: blocks are only two-byte aligned
__device__ __forceinline__ int load_b2(const void* ptr, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(ptr);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// native_mmvq's Q6KTraits::load for lane `iqs`: the weight half of one virtual thread's dot
struct W6 {
    int vl, vh;
    int sc;      // the two signed scales, bytes 0 and 1
    float d;
};
__device__ __forceinline__ W6 q6_load(const Q6KBlock* __restrict__ b, int iqs) {
    W6 r;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    r.vl = load_b2(b->ql, iqs);
    r.vh = load_b2(b->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    r.sc = (int) (uint8_t) b->scales[scale_offset] | ((int) (uint8_t) b->scales[scale_offset + 4] << 8);
    r.d = __half2float(b->d);
    return r;
}
// a column in shared memory: per q8_1 block b and position p (0..7), {q[p], the block's scale as float}
__device__ __forceinline__ float q6_apply(const W6& r, const int2* __restrict__ x, int kby, int iqs) {
    const int bo = 4 * (iqs / 16) + (iqs % 16) / 8;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 e = x[(kby + bo + 2 * i) * 8 + iqs % 8];
        const int sc = (int) (int8_t) (r.sc >> (8 * i));
        const int vil = (r.vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += __int_as_float(e.y) * (DP4A(vi, e.x, 0) * sc);
    }
    return r.d * sumf;
}

// the running (max, its first row, sum of exp(l - max)) of the logits a warp has produced
struct Top {
    float m;
    int idx;   // 0x7fffffff: no rows yet
    float s;
    __device__ __forceinline__ void init() {
        m = __int_as_float(0xff800000);
        idx = 0x7fffffff;
        s = 0.0f;
    }
    __device__ __forceinline__ void take(float l, int row) {
        if (l > m) {
            s = s * __expf(m - l) + 1.0f;
            m = l;
            idx = row;
        } else {
            s += __expf(l - m);
            if (l == m && row < idx) idx = row;
        }
    }
    __device__ __forceinline__ void merge(const Top& o) {
        if (o.idx == 0x7fffffff) return;   // no rows
        if (idx == 0x7fffffff || o.m > m) {
            s = o.s + s * __expf(m - o.m);
            m = o.m;
            idx = o.idx;
        } else {
            s += o.s * __expf(o.m - m);
            if (o.m == m && o.idx < idx) idx = o.idx;
        }
    }
};

// Lane L stands for native_mmvq's threads L, L+32, L+64, L+96, whose blocks are kbx = v, v + 4, v + 8 (v = tid / 32);
// their sums are added in the cross-warp order before the same xor tree.  The next row's weights are loaded while
// this one is computed.
template <int BPR, int NC, bool TOP = false>
__device__ __forceinline__ void q6k_rows(const Q6KBlock* __restrict__ w, const int2* __restrict__ xe, float* __restrict__ y,
                                         int n_out, int row0, int stride, int lane, Top* top = nullptr,
                                         const int32_t* __restrict__ map = nullptr) {
    constexpr int XBLK = BPR * (QK / Q8K);
    W6 cur[BPR];
    if (row0 < n_out) {
#pragma unroll
        for (int c = 0; c < BPR; ++c) cur[c] = q6_load(w + (size_t) row0 * BPR + q6k_kb<BPR>(c), lane);
    }
    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        W6 nxt[BPR];
        if (nrow < n_out) {
#pragma unroll
            for (int c = 0; c < BPR; ++c) nxt[c] = q6_load(w + (size_t) nrow * BPR + q6k_kb<BPR>(c), lane);
        }
        auto run_beat = [&]<int C0, int CN>() {
            float p[VT][CN];
#pragma unroll
            for (int v = 0; v < VT; ++v)
#pragma unroll
                for (int j = 0; j < CN; ++j) p[v][j] = 0.0f;
#pragma unroll
            for (int c = 0; c < BPR; ++c)
#pragma unroll
                for (int j = 0; j < CN; ++j)
                    p[q6k_vt<BPR>(c)][j] += q6_apply(cur[c], xe + (size_t) (C0 + j) * XBLK * 8, q6k_kb<BPR>(c) * (QK / Q8K), lane);
#pragma unroll
            for (int j = 0; j < CN; ++j) {
                float t = p[0][j];
#pragma unroll
                for (int v = 1; v < VT; ++v) t += p[v][j];
                t = warp_sum(t);
                if constexpr (TOP) {
                    // a row whose id is negative holds no token: it never wins and adds nothing to the sum
                    if (map != nullptr && map[row] < 0) t = __int_as_float(0xff800000);
                    else top->take(t, row);
                }
                if (lane == 0) y[(size_t) (C0 + j) * n_out + row] = t;
            }
        };
        run_beat.template operator()<0, (NC < 8 ? NC : 8)>();
        if constexpr (NC > 8) run_beat.template operator()<8, (NC > 8 ? NC - 8 : 1)>();
#pragma unroll
        for (int c = 0; c < BPR; ++c) cur[c] = nxt[c];
    }
}

template <int BPR, int NC>
__global__ void __launch_bounds__(WPB * WARP) q6k_head_kernel(const Q6KBlock* __restrict__ w,
                                                              const Q81Block* __restrict__ x, float* __restrict__ y,
                                                              int n_out) {
    constexpr int XBLK = BPR * (QK / Q8K);   // q8_1 blocks per column
    extern __shared__ __align__(16) int2 xe[];
    for (int i = threadIdx.x; i < NC * XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    q6k_rows<BPR, NC>(w, xe, y, n_out, blockIdx.x * WPB + warp, gridDim.x * WPB, lane);
}

// One column, n_in 2048 or 2560: the logits, and the argmax (first on ties) with its softmax probability over all rows,
// by block partials and the last block's merge; `map` turns the row into a token id.
template <int BPR>
__global__ void __launch_bounds__(WPB * WARP) q6k_head_top1_kernel(const Q6KBlock* __restrict__ w,
                                                                   const Q81Block* __restrict__ x,
                                                                   float* __restrict__ y, int n_out,
                                                                   const int32_t* __restrict__ map, int* __restrict__ out_id,
                                                                   float* __restrict__ out_prob, float* __restrict__ part,
                                                                   unsigned* __restrict__ count) {
    constexpr int XBLK = BPR * (QK / Q8K);
    __shared__ __align__(16) int2 xe[XBLK * 8];
    __shared__ Top wt[WPB];
    __shared__ bool last;
    for (int i = threadIdx.x; i < XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Top top;
    top.init();
    q6k_rows<BPR, 1, true>(w, xe, y, n_out, blockIdx.x * WPB + warp, gridDim.x * WPB, lane, &top, map);
    if (lane == 0) wt[warp] = top;
    __syncthreads();
    if (threadIdx.x == 0) {
        Top b = wt[0];
        for (int i = 1; i < WPB; ++i) b.merge(wt[i]);
        part[3 * blockIdx.x] = b.m;
        part[3 * blockIdx.x + 1] = __int_as_float(b.idx);
        part[3 * blockIdx.x + 2] = b.s;
        __threadfence();
        last = atomicAdd(count, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    Top g;   // each thread a strided share of the block partials, then the block
    g.init();
    for (int i = threadIdx.x; i < (int) gridDim.x; i += blockDim.x) {
        Top o;
        o.m = __ldcg(part + 3 * i);
        o.idx = __float_as_int(__ldcg(part + 3 * i + 1));
        o.s = __ldcg(part + 3 * i + 2);
        g.merge(o);
    }
    for (int off = 16; off > 0; off >>= 1) {
        Top o;
        o.m = __shfl_xor_sync(0xffffffffu, g.m, off);
        o.idx = __shfl_xor_sync(0xffffffffu, g.idx, off);
        o.s = __shfl_xor_sync(0xffffffffu, g.s, off);
        g.merge(o);
    }
    if (lane == 0) wt[warp] = g;
    __syncthreads();
    if (threadIdx.x == 0) {
        Top b = wt[0];
        for (int i = 1; i < WPB; ++i) b.merge(wt[i]);
        const int id = b.idx < n_out ? b.idx : 0;
        *out_id = map != nullptr ? map[id] : id;
        *out_prob = 1.0f / b.s;
        *count = 0u;
    }
}

template <int BPR, int NC>
void launch_nc(const void* w, const void* x, float* y, int n_out, cudaStream_t s) {
    constexpr int XBLK = BPR * (QK / Q8K);
    // one resident wave: every warp walks rows with the grid's stride
    static int grid_max[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = opt_in_device("q6k_head");
    const size_t smem = (size_t) NC * XBLK * 8 * sizeof(int2);
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(q6k_head_kernel<BPR, NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem),
                         "q6k_head");
            int sms = 0, per_sm = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_head_kernel<BPR, NC>, WPB * WARP, smem);
            grid_max[dev] = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
            ready[dev].store(true, std::memory_order_release);
        }
    }
    const long long want = ((long long) n_out + WPB - 1) / WPB;
    const unsigned grid = (unsigned) (want < grid_max[dev] ? want : grid_max[dev]);
    q6k_head_kernel<BPR, NC><<<grid, WPB * WARP, smem, s>>>((const Q6KBlock*) w, (const Q81Block*) x, y, n_out);
}

template <int BPR, int NC>
__global__ void __launch_bounds__(WPB * WARP) q6k_rows_mapped_kernel(const Q6KBlock* __restrict__ w,
                                                                     const int32_t* __restrict__ rows,
                                                                     const Q81Block* __restrict__ x,
                                                                     float* __restrict__ y, int n_rows) {
    constexpr int XBLK = BPR * (QK / Q8K);
    extern __shared__ __align__(16) int2 xe[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    pdl_wait();
    for (int i = threadIdx.x; i < NC * XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    __syncthreads();

    W6 cur[BPR] = {};
    int wid_cur = -1;
    if (row0 < n_rows) {
        wid_cur = __ldg(rows + row0);
        if (wid_cur >= 0) {
#pragma unroll
            for (int c = 0; c < BPR; ++c) cur[c] = q6_load(w + (size_t) wid_cur * BPR + q6k_kb<BPR>(c), lane);
        }
    }
    for (int row = row0; row < n_rows; row += stride) {
        const int nrow = row + stride;
        W6 nxt[BPR] = {};
        int wid_nxt = -1;
        if (nrow < n_rows) {
            wid_nxt = __ldg(rows + nrow);
            if (wid_nxt >= 0) {
#pragma unroll
                for (int c = 0; c < BPR; ++c) nxt[c] = q6_load(w + (size_t) wid_nxt * BPR + q6k_kb<BPR>(c), lane);
            }
        }
        if (wid_cur >= 0) {
            auto run_beat = [&]<int C0, int CN>() {
                float p[VT][CN];
#pragma unroll
                for (int v = 0; v < VT; ++v)
#pragma unroll
                    for (int j = 0; j < CN; ++j) p[v][j] = 0.0f;
#pragma unroll
                for (int c = 0; c < BPR; ++c)
#pragma unroll
                    for (int j = 0; j < CN; ++j)
                        p[q6k_vt<BPR>(c)][j] += q6_apply(cur[c], xe + (size_t) (C0 + j) * XBLK * 8, q6k_kb<BPR>(c) * (QK / Q8K), lane);
#pragma unroll
                for (int j = 0; j < CN; ++j) {
                    float t = p[0][j];
#pragma unroll
                    for (int v = 1; v < VT; ++v) t += p[v][j];
                    t = warp_sum(t);
                    if (lane == C0 + j) y[(size_t) (C0 + j) * n_rows + row] = t;
                }
            };
            run_beat.template operator()<0, (NC < 8 ? NC : 8)>();
            if constexpr (NC > 8) run_beat.template operator()<8, (NC > 8 ? NC - 8 : 1)>();
        } else {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * n_rows + row] = __int_as_float(0xff800000);
        }
        wid_cur = wid_nxt;
#pragma unroll
        for (int c = 0; c < BPR; ++c) cur[c] = nxt[c];
    }
}

template <int BPR, int NC>
void launch_rows_mapped_nc(const void* w, const int32_t* rows, const void* x, float* y, int n_rows, cudaStream_t s) {
    constexpr int XBLK = BPR * (QK / Q8K);
    static int grid_max[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = opt_in_device("q6k_rows_mapped");
    const size_t smem = (size_t) NC * XBLK * 8 * sizeof(int2);
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(q6k_rows_mapped_kernel<BPR, NC>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem),
                         "q6k_rows_mapped");
            int sms = 0, per_sm = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_rows_mapped_kernel<BPR, NC>, WPB * WARP, smem);
            grid_max[dev] = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
            ready[dev].store(true, std::memory_order_release);
        }
    }
    const long long want = ((long long) n_rows + WPB - 1) / WPB;
    const unsigned grid = (unsigned) (want < grid_max[dev] ? want : grid_max[dev]);
    launch_pdl(q6k_rows_mapped_kernel<BPR, NC>, dim3(grid), dim3(WPB * WARP), smem, s,
               (const Q6KBlock*) w, rows, (const Q81Block*) x, y, n_rows);
}

template <int BPR>
void launch_rows_mapped_bpr(const void* w, const int32_t* rows, const void* x, float* y, int n_rows, int ncols,
                            cudaStream_t s) {
    switch (ncols) {
        case 1: launch_rows_mapped_nc<BPR, 1>(w, rows, x, y, n_rows, s); break;
        case 2: launch_rows_mapped_nc<BPR, 2>(w, rows, x, y, n_rows, s); break;
        case 3: launch_rows_mapped_nc<BPR, 3>(w, rows, x, y, n_rows, s); break;
        case 4: launch_rows_mapped_nc<BPR, 4>(w, rows, x, y, n_rows, s); break;
        case 5: launch_rows_mapped_nc<BPR, 5>(w, rows, x, y, n_rows, s); break;
        case 6: launch_rows_mapped_nc<BPR, 6>(w, rows, x, y, n_rows, s); break;
        case 7: launch_rows_mapped_nc<BPR, 7>(w, rows, x, y, n_rows, s); break;
        case 8: launch_rows_mapped_nc<BPR, 8>(w, rows, x, y, n_rows, s); break;
        case 9: launch_rows_mapped_nc<BPR, 9>(w, rows, x, y, n_rows, s); break;
        case 10: launch_rows_mapped_nc<BPR, 10>(w, rows, x, y, n_rows, s); break;
        case 11: launch_rows_mapped_nc<BPR, 11>(w, rows, x, y, n_rows, s); break;
        case 12: launch_rows_mapped_nc<BPR, 12>(w, rows, x, y, n_rows, s); break;
        case 13: launch_rows_mapped_nc<BPR, 13>(w, rows, x, y, n_rows, s); break;
        case 14: launch_rows_mapped_nc<BPR, 14>(w, rows, x, y, n_rows, s); break;
        case 15: launch_rows_mapped_nc<BPR, 15>(w, rows, x, y, n_rows, s); break;
        default: launch_rows_mapped_nc<BPR, 16>(w, rows, x, y, n_rows, s); break;
    }
}

template <int BPR>
void launch_mmvq_bpr(const void* weights, const void* x_q8_1, float* y, int n_out, int ncols, cudaStream_t s) {
    switch (ncols) {
        case 1: launch_nc<BPR, 1>(weights, x_q8_1, y, n_out, s); break;
        case 2: launch_nc<BPR, 2>(weights, x_q8_1, y, n_out, s); break;
        case 3: launch_nc<BPR, 3>(weights, x_q8_1, y, n_out, s); break;
        case 4: launch_nc<BPR, 4>(weights, x_q8_1, y, n_out, s); break;
        case 5: launch_nc<BPR, 5>(weights, x_q8_1, y, n_out, s); break;
        case 6: launch_nc<BPR, 6>(weights, x_q8_1, y, n_out, s); break;
        case 7: launch_nc<BPR, 7>(weights, x_q8_1, y, n_out, s); break;
        case 8: launch_nc<BPR, 8>(weights, x_q8_1, y, n_out, s); break;
        case 9: launch_nc<BPR, 9>(weights, x_q8_1, y, n_out, s); break;
        case 10: launch_nc<BPR, 10>(weights, x_q8_1, y, n_out, s); break;
        case 11: launch_nc<BPR, 11>(weights, x_q8_1, y, n_out, s); break;
        case 12: launch_nc<BPR, 12>(weights, x_q8_1, y, n_out, s); break;
        case 13: launch_nc<BPR, 13>(weights, x_q8_1, y, n_out, s); break;
        case 14: launch_nc<BPR, 14>(weights, x_q8_1, y, n_out, s); break;
        case 15: launch_nc<BPR, 15>(weights, x_q8_1, y, n_out, s); break;
        default: launch_nc<BPR, 16>(weights, x_q8_1, y, n_out, s); break;
    }
}

template <int BPR>
void launch_top1_bpr(const void* weights, const void* x_q8_1, float* y, int n_out, const int32_t* map,
                     int* out_id, float* out_prob, void* scratch, cudaStream_t s) {
    static int grid_max[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (grid_max[dev] == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_head_top1_kernel<BPR>, WPB * WARP, 0);
        grid_max[dev] = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        if (grid_max[dev] > 4096) grid_max[dev] = 4096;
    }
    const long long want = ((long long) n_out + WPB - 1) / WPB;
    const unsigned grid = (unsigned) (want < grid_max[dev] ? want : grid_max[dev]);
    float* part = (float*) scratch;
    unsigned* count = (unsigned*) ((char*) scratch + 4096 * 3 * sizeof(float));
    q6k_head_top1_kernel<BPR><<<grid, WPB * WARP, 0, s>>>((const Q6KBlock*) weights, (const Q81Block*) x_q8_1, y, n_out,
                                                          map, out_id, out_prob, part, count);
}

// ---- the 2-bit copy and the two-stage argmax (head_proxy.cuh)

// The approximate pass over the 2-bit copy, a tile of 32 rows a block (head_proxy.cuh).
template <int BPR>
__global__ void __launch_bounds__(128) proxy_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                         const px::X81* __restrict__ x, int n_rows,
                                                         const int32_t* __restrict__ map, float2* __restrict__ cand,
                                                         float2* __restrict__ part) {
    constexpr int kProxyIn = BPR * QK;
    __shared__ px::ScoreShared<kProxyIn> sh;
    px::score_tile<kProxyIn, true>(sh, (int) blockIdx.x, wq, sc, x, n_rows, map, cand, part);
}

// One row's logit by one warp, in q6k_rows' order (the same bits as its one-column result).
template <int BPR>
__device__ __forceinline__ float q6k_row_one(const Q6KBlock* __restrict__ w, const int2* __restrict__ x, int lane) {
    float p[VT] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < BPR; ++c) p[q6k_vt<BPR>(c)] += q6_apply(q6_load(w + q6k_kb<BPR>(c), lane), x, q6k_kb<BPR>(c) * (QK / Q8K), lane);
    float t = p[0];
#pragma unroll
    for (int v = 1; v < VT; ++v) t += p[v];
    return warp_sum(t);
}

// One thread per 32-weight group: the group's dequantized Q6_K values to the 2-bit copy (copy row r from weight row
// rows[r] when `rows` is given, else row r).
template <int BPR>
__global__ void q6k_proxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t row0, int64_t n,
                                      uint4* __restrict__ wq, uint16_t* __restrict__ sc, const int32_t* __restrict__ rows) {
    constexpr int G32 = BPR * 8;
    constexpr int kProxyIn = BPR * QK;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * G32) return;
    const int64_t row = row0 + i / G32;
    const int g = (int) (i % G32);
    const int64_t wr = rows != nullptr ? (int64_t) rows[row] : row;
    const Q6KBlock* b = q6 + (size_t) wr * BPR + g / 8;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) {
        const int k = (g % 8) * 32 + l;   // the weight within the block
        const int h = k / 128, quarter = (k % 128) / 32, ll = k % 32;
        const int lo = (b->ql[64 * h + ll + 32 * (quarter & 1)] >> (4 * (quarter >> 1))) & 0xF;
        const int hi = (b->qh[32 * h + ll] >> (2 * quarter)) & 3;
        w[l] = d * (float) b->scales[8 * h + ll / 16 + 2 * quarter] * (float) ((lo | (hi << 4)) - 32);
    }
    px::pack_group<kProxyIn, true>(w, row, g, wq, sc);
}

// One block: the rows near the best approximate score are scored exactly (a warp per row), the exact best is the pick.
// `by_map`: w is the whole head and row r is w's row map[r].
template <int BPR>
__global__ void __launch_bounds__(512) q6k_proxy_final_kernel(const Q6KBlock* __restrict__ w,
                                                              const Q81Block* __restrict__ x, int n_tiles,
                                                              const int32_t* __restrict__ map,
                                                              const float2* __restrict__ cand,
                                                              const float2* __restrict__ part, int* __restrict__ out_id,
                                                              float* __restrict__ out_prob, int by_map) {
    constexpr int XBLK = BPR * (QK / Q8K);
    __shared__ __align__(16) int2 xe[XBLK * 8];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    const int n = px::collect<true, true>(f, n_tiles, map, cand, out_id, out_prob);
    if (n == 0) return;
    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        const float y = q6k_row_one<BPR>(w + (size_t) (by_map ? __ldg(map + r) : r) * BPR, xe, lane);
        if (lane == 0) f.ex[c] = y;
    }
    __syncthreads();
    if (warp != 0) return;
    px::pick<true, true>(f, n, n_tiles, map, part, out_id, out_prob);
}

// ---- the verify head: a 2-bit copy of every row scored on the tensor cores, then exact rescoring near the top

// Copy layout, per tile of 16 rows and quad q of 32-weight groups (groups 4q..4q+3): one uint4 of levels per lane of
// an m16n8k32 A fragment (word k: group 4q+k), then per row pair (g, g + 8) a uint4 of four half2 scales.  Word k of
// lane (g, t) holds the levels of rows g and g + 8 at k-offsets 4t..4t+3 and 16+4t..16+4t+3: register r of the
// fragment is (word >> 2r) & 0x03030303.
constexpr int VHIST = 1024;          // bins per column of the block-maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block
constexpr int VLIST = 8 * VRESCORE;  // its list: two scan steps of 4 rows per thread
constexpr float VDELTA = 4.0f;       // rescored: within this of the column's 64th best (approximate) logit
constexpr int VKEEP = 64;            // the sampler's widest list

__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int64_t n, int bpr) { return vtiles(n) * (size_t) (bpr * 2) * 32 * 16; }

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned done_score;
    float thr[16];
    unsigned hist[16][VHIST];
};

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// One thread per (row, group): the group's dequantized Q6_K values fitted as head_proxy.cuh fits them, its levels
// or-ed into the zeroed copy.
template <int BPR>
__global__ void q6k_vproxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t n, uint32_t* __restrict__ wq,
                                       __half* __restrict__ sc) {
    constexpr int G32 = BPR * 8;
    constexpr int VQ = BPR * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * G32) return;
    const int64_t row = i / G32;
    const int g = (int) (i % G32);
    const Q6KBlock* b = q6 + (size_t) row * BPR + g / 8;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) {
        const int k = (g % 8) * 32 + l;
        const int h = k / 128, quarter = (k % 128) / 32, ll = k % 32;
        const int lo = (b->ql[64 * h + ll + 32 * (quarter & 1)] >> (4 * (quarter >> 1))) & 0xF;
        const int hi = (b->qh[32 * h + ll] >> (2 * quarter)) & 3;
        w[l] = d * (float) b->scales[8 * h + ll / 16 + 2 * quarter] * (float) ((lo | (hi << 4)) - 32);
    }
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, k = g % 4;
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
        for (int half = 0; half < 2; ++half)   // registers hi8 (k-offsets 4t..) and 2 + hi8 (16 + 4t..)
            for (int bb = 0; bb < 4; ++bb)
                word |= (uint32_t) px::level(w[16 * half + 4 * t + bb], sh) << (8 * bb + 2 * (2 * half + hi8));
        atomicOr(wq + ((tile * VQ + q) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + q) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

// Approximate logits of every row into y, persistent blocks of four warps; warp w holds groups GPW*w..GPW*w+GPW-1 of every
// tile (its column fragments stay in registers) and the block adds the four partial sums in warp order.  Each block
// adds its per-column maximum to the histogram.
template <int BPR, int NC>
__global__ void __launch_bounds__(128) q6k_vscore_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc,
                                                         const Q81Block* __restrict__ x, float* __restrict__ y,
                                                         int n_out, VScratch* __restrict__ vs,
                                                         const int* __restrict__ col_from) {
    constexpr int NB = (NC + 7) / 8;
    constexpr int G32 = BPR * 8;
    constexpr int VQ = BPR * 2;
    constexpr int QPW = VQ / 4;
    constexpr int GPW = G32 / 4;
    __shared__ float4 xf[G32][4 * NB];   // per group and column pair: the two scales, then -1.5 x scale x sum of q
    __shared__ float red[4][16][8 * NB + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[QPW], cs[QPW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < QPW; ++j) {   // constant data: read before the wait
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QPW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QPW + j) * 8 + g);
        }
    }
    pdl_wait();
    // no column's pick is used: every block leaves at once (no histogram entry, so the scratch stays clear)
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    for (int i = tid; i < G32 * 8 * NB; i += 128) {
        const int grp = i / (8 * NB), col = i % (8 * NB);
        float dd = 0.0f, xs = 0.0f;
        if (col < NC) {
            const Q81Block* b = x + (size_t) col * G32 + grp;
            const int* q = reinterpret_cast<const int*>(b->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            dd = __low2float(b->ds);
            xs = -1.5f * dd * (float) sum;
        }
        float* f = reinterpret_cast<float*>(&xf[grp][col >> 1]);
        f[col & 1] = dd;
        f[2 + (col & 1)] = xs;
    }
    uint32_t bf[GPW][NB][2];
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int grp = warp * GPW + j;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int col = 8 * b + g;
            if (col < NC) {
                const int* q = reinterpret_cast<const int*>(x[(size_t) col * G32 + grp].qs);
                bf[j][b][0] = (uint32_t) __ldg(q + t);
                bf[j][b][1] = (uint32_t) __ldg(q + 4 + t);
            } else {
                bf[j][b][0] = bf[j][b][1] = 0u;
            }
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol_base = tid >> 4;
    float vmax[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) vmax[b] = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[QPW], ns[QPW];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QPW + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QPW + j) * 8 + g);
            }
        }
        float acc[NB][4];
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[b][r] = 0.0f;
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    int c[4];
                    mma_s8(c, a, bf[jj][b][0], bf[jj][b][1]);
                    const float4 f = xf[warp * GPW + jj][4 * b + t];
                    acc[b][0] += s2.x * fmaf(f.x, (float) c[0], f.z);
                    acc[b][1] += s2.x * fmaf(f.y, (float) c[1], f.w);
                    acc[b][2] += s2.y * fmaf(f.x, (float) c[2], f.z);
                    acc[b][3] += s2.y * fmaf(f.y, (float) c[3], f.w);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            red[warp][g][8 * b + 2 * t] = acc[b][0];
            red[warp][g][8 * b + 2 * t + 1] = acc[b][1];
            red[warp][g + 8][8 * b + 2 * t] = acc[b][2];
            red[warp][g + 8][8 * b + 2 * t + 1] = acc[b][3];
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int ocol = 8 * b + ocol_base;
            if (ocol < NC) {
                const float v = ((red[0][orow][ocol] + red[1][orow][ocol]) + red[2][orow][ocol]) + red[3][orow][ocol];
                y[(size_t) ocol * n_out + (size_t) tile * 16 + orow] = v;
                vmax[b] = fmaxf(vmax[b], v);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < QPW; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
    }
    // the block's column maxima (16 lanes per column) into the histogram
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        float vm = vmax[b];
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        const int ocol = 8 * b + ocol_base;
        if ((lane & 15) == 0 && ocol < NC && vm > __int_as_float(0xff800000)) {
            const int bin = min(VHIST - 1, max(0, (int) floorf(vm * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[ocol][bin], 1u);
        }
    }
    // the last block: each column's threshold, the lower edge of the bin holding the 64th largest block maximum
    // (so at or below the 64th largest logit) less VDELTA; then the histogram is cleared
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += 4) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than VKEEP maxima, or the lowest bin: every row
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

// The rows at or above their column's threshold, rescored exactly (q6k_rows' bits).  Each block scans its slots of 4
// rows and lists its rows in shared memory; whenever another scan step could overflow the list, and at the end, the
// block's warps rescore the list, a warp per (row, column).  Every listed row is rescored whatever the count, so a
// column's rows are the same bits at every window width.
template <int BPR>
__global__ void __launch_bounds__(VRESCORE) q6k_vrescore_kernel(const Q6KBlock* __restrict__ w,
                                                           const Q81Block* __restrict__ x, float* __restrict__ y,
                                                           int n_out, int ncols, const VScratch* __restrict__ vs,
                                                           const int* __restrict__ col_from) {
    constexpr int XBLK = BPR * (QK / Q8K);
    extern __shared__ __align__(16) int2 xv[];   // the columns' q8_1 values, then the block's list
    uint32_t* list = reinterpret_cast<uint32_t*>(xv + (size_t) ncols * XBLK * 8);
    __shared__ float thr[16];
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    // the columns below `cf` keep their approximate logits: their picks are discarded
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    for (int i = tid; i < ncols * XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xv[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    if (tid < ncols) thr[tid] = __ldcg(&vs->thr[tid]);
    if (tid == 0) count = 0u;
    __syncthreads();
    const int n4 = n_out / 4;
    const int total = ncols * n4;
    constexpr int step = VRESCORE;
    for (int i0 = cf * n4 + blockIdx.x * step; i0 < total; i0 += gridDim.x * step) {
        const int i = i0 + tid;
        unsigned m = 0u;
        int col = 0, r4 = 0;
        if (i < total) {
            col = i / n4;
            r4 = i - col * n4;
            const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t) col * n_out) + r4);
            const float th = thr[col];
            m = (v.x >= th ? 1u : 0u) | (v.y >= th ? 2u : 0u) | (v.z >= th ? 4u : 0u) | (v.w >= th ? 8u : 0u);
        }
        const int cnt = __popc(m);
        int pre = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;   // the list cannot take another step
        if (wtot > 0) {
            unsigned base = 0;
            if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
            base += (unsigned) (pre - cnt);
            for (int b = 0; b < 4; ++b)
                if (m & (1u << b)) list[base++] = ((uint32_t) col << 18) | (uint32_t) (4 * r4 + b);
        }
        // one decision per block, taken after every write of the step; the count is read only inside, where
        // nothing writes it before the reset's barrier
        if (__syncthreads_or(full) || i0 + gridDim.x * step >= total) {
            const unsigned n = count;
            for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                const uint32_t e = list[c];
                const int row = (int) (e & 0x3ffffu), cc = (int) (e >> 18);
                const float v = q6k_row_one<BPR>(w + (size_t) row * BPR, xv + (size_t) cc * XBLK * 8, lane);
                if (lane == 0) y[(size_t) cc * n_out + row] = v;
            }
            __syncthreads();
            if (tid == 0) count = 0u;
            __syncthreads();
        }
    }
}

size_t vrescore_smem(int bpr, int ncols) {
    return (size_t) ncols * (size_t) (bpr * (QK / Q8K)) * 8 * sizeof(int2) + VLIST * sizeof(uint32_t);
}

// One grid size for every column count: the blocks' rows, so their maxima and the thresholds, and with them which rows
// are exact, do not depend on the window's width.
template <int BPR>
int vscore_grid(int n_out) {
    static int grid_max[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (grid_max[dev] == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_vscore_kernel<BPR, 8>, 128, 0);
        grid_max[dev] = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
    }
    const int tiles = n_out / 16;
    return tiles < grid_max[dev] ? tiles : grid_max[dev];
}

template <int BPR, int NC>
void vscore_launch(const void* proxy, const void* x, float* y, int n_out, VScratch* vs, const int* col_from,
                   cudaStream_t s) {
    const unsigned grid = (unsigned) vscore_grid<BPR>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(n_out, BPR));
    launch_pdl(q6k_vscore_kernel<BPR, NC>, dim3(grid), dim3(128), 0, s, wq, sc, (const Q81Block*) x, y, n_out, vs, col_from);
}

template <int BPR>
void launch_vhead_bpr(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_out, int ncols,
                      VScratch* vs, const int* col_from, cudaStream_t s) {
    switch (ncols) {
        case 1: vscore_launch<BPR, 1>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 2: vscore_launch<BPR, 2>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 3: vscore_launch<BPR, 3>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 4: vscore_launch<BPR, 4>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 5: vscore_launch<BPR, 5>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 6: vscore_launch<BPR, 6>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 7: vscore_launch<BPR, 7>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 8: vscore_launch<BPR, 8>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 9: vscore_launch<BPR, 9>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 10: vscore_launch<BPR, 10>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 11: vscore_launch<BPR, 11>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 12: vscore_launch<BPR, 12>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 13: vscore_launch<BPR, 13>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 14: vscore_launch<BPR, 14>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 15: vscore_launch<BPR, 15>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        default: vscore_launch<BPR, 16>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
    }
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = opt_in_device("q6k_vhead");
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            opt_in_check(cudaFuncSetAttribute(q6k_vrescore_kernel<BPR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int) vrescore_smem(BPR, 16)),
                         "q6k_vhead");
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    launch_pdl(q6k_vrescore_kernel<BPR>, dim3((unsigned) sms[dev]), dim3(VRESCORE), vrescore_smem(BPR, ncols), s,
               (const Q6KBlock*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols, (const VScratch*) vs, col_from);
}

}  // namespace

bool q6k_head_supported(int n_in, int ncols) { return (n_in == 2048 || n_in == 2560) && ncols >= 1 && ncols <= 16; }

size_t q6k_head_top1_scratch_bytes() { return 4096 * 3 * sizeof(float) + 256; }

bool q6k_head_top1(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, const int32_t* map,
                   int* out_id, float* out_prob, void* scratch, void* stream) {
    if ((n_in != 2048 && n_in != 2560) || n_out <= 0 || !weights || !x_q8_1 || !y || !out_id || !out_prob || !scratch)
        return false;
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_top1_bpr<8>(weights, x_q8_1, y, n_out, map, out_id, out_prob, scratch, s);
    else launch_top1_bpr<10>(weights, x_q8_1, y, n_out, map, out_id, out_prob, scratch, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_head_top1: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool q6k_head_mmvq_rows_multi(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in,
                              int n_rows, int ncols, void* stream) {
    if (!q6k_head_supported(n_in, ncols) || n_rows <= 0 || !weights || !rows || !x_q8_1 || !y || !stream)
        return false;
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_rows_mapped_bpr<8>(weights, rows, x_q8_1, y, n_rows, ncols, s);
    else launch_rows_mapped_bpr<10>(weights, rows, x_q8_1, y, n_rows, ncols, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_head_mmvq_rows_multi: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void q6k_head_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!q6k_head_supported(n_in, ncols) || n_out <= 0 || !weights || !x_q8_1 || !y) {
        basalt::log::error("basalt", "q6k_head_mmvq: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_mmvq_bpr<8>(weights, x_q8_1, y, n_out, ncols, s);
    else launch_mmvq_bpr<10>(weights, x_q8_1, y, n_out, ncols, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_head_mmvq: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void q6k_proxy_pack(const void* q6k_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream,
                    const int32_t* rows, int n_in) {
    if (n <= 0) return;
    if (n_in != 2048 && n_in != 2560) {
        basalt::log::error("basalt", "q6k_proxy_pack: unsupported n_in %d", n_in);
        std::exit(1);
    }
    const int64_t total = n * (n_in / 32);
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048)
        q6k_proxy_pack_kernel<8><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
            (const Q6KBlock*) q6k_rows, row0, n, (uint4*) proxy, px::scales(proxy, n_cap, 2048), rows);
    else
        q6k_proxy_pack_kernel<10><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
            (const Q6KBlock*) q6k_rows, row0, n, (uint4*) proxy, px::scales(proxy, n_cap, 2560), rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_proxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool q6k_proxy_top1(const void* proxy, const void* q6k_rows, const void* x_q8_1, int n_rows, int64_t n_cap,
                    const int32_t* map, int* out_id, float* out_prob, void* scratch, void* stream, bool rows_by_map,
                    int n_in) {
    if ((n_in != 2048 && n_in != 2560) || n_rows <= 0 || n_rows > n_cap || !proxy || !q6k_rows || !x_q8_1 || !map ||
        !out_id || !out_prob || !scratch)
        return false;
    const int tiles = (int) px::tiles(n_rows);
    const uint4* wq = (const uint4*) proxy;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(proxy), n_cap, n_in);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_cap) * px::kPer;
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) {
        launch_pdl(proxy_score_kernel<8>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc,
                   (const px::X81*) x_q8_1, n_rows, map, cand, part);
        launch_pdl(q6k_proxy_final_kernel<8>, dim3(1), dim3(512), 0, s, (const Q6KBlock*) q6k_rows,
                   (const Q81Block*) x_q8_1, tiles, map, (const float2*) cand, (const float2*) part, out_id, out_prob,
                   rows_by_map ? 1 : 0);
    } else {
        launch_pdl(proxy_score_kernel<10>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc,
                   (const px::X81*) x_q8_1, n_rows, map, cand, part);
        launch_pdl(q6k_proxy_final_kernel<10>, dim3(1), dim3(512), 0, s, (const Q6KBlock*) q6k_rows,
                   (const Q81Block*) x_q8_1, tiles, map, (const float2*) cand, (const float2*) part, out_id, out_prob,
                   rows_by_map ? 1 : 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_proxy_top1: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

size_t q6k_vproxy_bytes(int64_t n, int n_in) {
    if ((n_in != 2048 && n_in != 2560) || n <= 0 || n % 16 != 0) return 0;
    const int bpr = n_in / QK;
    return vlevels_bytes(n, bpr) + vtiles(n) * (size_t) (bpr * 2) * 8 * 16;
}

void q6k_vproxy_pack(const void* q6k_rows, int64_t n, void* proxy, void* stream, int n_in) {
    if ((n_in != 2048 && n_in != 2560) || n <= 0 || n % 16 != 0) {
        basalt::log::error("basalt", "q6k_vproxy_pack: unsupported shape (n %lld, n_in %d)", (long long) n, n_in);
        std::exit(1);
    }
    const int bpr = n_in / QK;
    const auto s = (cudaStream_t) stream;
    const size_t lv_b = vlevels_bytes(n, bpr);
    cudaMemsetAsync(proxy, 0, lv_b, s);
    const int64_t total = n * (bpr * 8);
    if (bpr == 8)
        q6k_vproxy_pack_kernel<8><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
            (const Q6KBlock*) q6k_rows, n, (uint32_t*) proxy, (__half*) ((char*) proxy + lv_b));
    else
        q6k_vproxy_pack_kernel<10><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
            (const Q6KBlock*) q6k_rows, n, (uint32_t*) proxy, (__half*) ((char*) proxy + lv_b));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vproxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t q6k_vhead_scratch_bytes(int max_cols) {
    const size_t cols = max_cols <= 8 ? 8u : 16u;
    return offsetof(VScratch, hist) + cols * (size_t) VHIST * sizeof(unsigned);
}

bool q6k_vhead_supported(int n_in, int n_out, int ncols) {
    return (n_in == 2048 || n_in == 2560) && n_out > 0 && n_out % 16 == 0 && n_out <= (1 << 18) && ncols >= 1 && ncols <= 16;
}

void q6k_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* scratch, void* stream, const int* col_from) {
    if (!q6k_vhead_supported(n_in, n_out, ncols) || !proxy || !weights || !x_q8_1 || !y || !scratch) {
        basalt::log::error("basalt", "q6k_vhead: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (n_in == 2048) launch_vhead_bpr<8>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, s);
    else launch_vhead_bpr<10>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
