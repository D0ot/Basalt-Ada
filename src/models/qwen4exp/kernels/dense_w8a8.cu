// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token: the dot of a head row
// with a token is one int32 sum over the whole K on the tensor cores and the row's fp32 scale and the token's scale
// meet once, in the epilogue.  The design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight
// scales, per-token activation scales, the scales applied to the accumulator at the end.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;
constexpr int kDefaultTok = 16;   // covers solo and dual-slot decode/verify windows without reallocating during capture
constexpr int kDefaultIn = 2048;

__device__ __forceinline__ int quant_val(float v, float s, float inv, bool use_inv) {
    const float scaled = use_inv ? (v * inv) : __fdiv_rn(v, s);
    return max(-127, min(127, __float2int_rn(scaled)));
}

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_launch_dependents();   // the head's blocks start, its first weight rows load, while this rounds the window
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    const bool use_inv = isfinite(inv);
    if (threadIdx.x == 0) xs[tok] = s;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = quant_val(v.x, s, inv, use_inv), q1 = quant_val(v.y, s, inv, use_inv),
                  q2 = quant_val(v.z, s, inv, use_inv), q3 = quant_val(v.w, s, inv, use_inv);
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    }
}

// one plane a (device, activation buffer): a plane follows its buffer's stream order
struct Plane {
    uint8_t* p = nullptr;
    std::size_t cap = 0;
    int n_in = 0, ncols = 0;
};

std::mutex& plane_mutex() {
    static std::mutex mu;
    return mu;
}

std::map<std::pair<int, const void*>, Plane>& plane_map() {
    static std::map<std::pair<int, const void*>, Plane> all;
    return all;
}

uint8_t* acquire_plane(const void* key, int n_in, int ncols, cudaStream_t s) {
    namespace i8 = basalt::prefill::i8;
    const std::size_t need = i8::plane_bytes(ncols, n_in);
    const std::size_t target = std::max(need, i8::plane_bytes(kDefaultTok, kDefaultIn));
    int dev = 0;
    cudaGetDevice(&dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess) {
        cudaGetLastError();
        cap = cudaStreamCaptureStatusNone;
    }
    std::lock_guard<std::mutex> lk(plane_mutex());
    Plane& pl = plane_map()[{dev, key}];
    if (pl.p == nullptr || pl.cap < need) {
        if (pl.p != nullptr && cap != cudaStreamCaptureStatusNone) {
            basalt::log::error("basalt", "w8a8: cannot grow scratch plane during CUDA graph capture (need %zu, cap %zu)",
                               need, pl.cap);
            std::exit(1);
        }
        uint8_t* next = nullptr;
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
        cudaThreadExchangeStreamCaptureMode(&mode);
        const cudaError_t err = cudaMalloc(&next, target);
        if (err == cudaSuccess && pl.p != nullptr) {
            cudaStreamSynchronize(s);
            cudaFree(pl.p);
        }
        cudaThreadExchangeStreamCaptureMode(&mode);
        if (err != cudaSuccess) {
            basalt::log::error("basalt", "w8a8: scratch allocation failed (%s)", cudaGetErrorString(err));
            std::exit(1);
        }
        pl.p = next;
        pl.cap = target;
    }
    pl.n_in = n_in;
    pl.ncols = ncols;
    return pl.p;
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    if (x == nullptr || key == nullptr || n_in <= 0 || n_in > kMaxIn || (n_in % 4) != 0 || ncols <= 0 || ncols > kMaxTok) {
        basalt::log::error("basalt", "w8a8_quantize: invalid shape or null buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    uint8_t* p = acquire_plane(key, n_in, ncols, s);
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, s, x, (int8_t*) p,
               i8::plane_scales(p, ncols, n_in), n_in, ncols);
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

const void* w8a8_act(const void* key, int n_in, int ncols) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(plane_mutex());
    const auto& all = plane_map();
    const auto it = all.find({dev, key});
    if (it == all.end() || it->second.p == nullptr || it->second.n_in != n_in || it->second.ncols != ncols) {
        basalt::log::error("basalt", "w8a8: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    return it->second.p;
}

}  // namespace basalt::kernels
