// include/basalt/kernels/cuda_device.hpp - lock-free per-ordinal CUDA device attribute caches
// and Ampere/Ada/Hopper L2 persistence window helpers (`cudaAccessPolicyWindow`).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>

#if defined(__CUDACC__) || defined(CUDART_VERSION)
#include <cuda_runtime.h>

namespace basalt::kernels {

inline constexpr int kMaxCachedCudaOrdinals = 64;

inline int cuda_resolve_ordinal(int ordinal) noexcept {
    if (ordinal >= 0) return ordinal < kMaxCachedCudaOrdinals ? ordinal : 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxCachedCudaOrdinals) {
        (void) cudaGetLastError();
        return 0;
    }
    return dev;
}

inline int cuda_sm_count(int ordinal = -1) noexcept {
    static std::atomic<int> cached[kMaxCachedCudaOrdinals] = {};
    const int dev = cuda_resolve_ordinal(ordinal);
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int raw = 0;
        if (cudaDeviceGetAttribute(&raw, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || raw <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = raw;
        }
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? v : 0;
}

inline int64_t cuda_l2_bytes(int ordinal = -1) noexcept {
    static std::atomic<int64_t> cached[kMaxCachedCudaOrdinals] = {};
    const int dev = cuda_resolve_ordinal(ordinal);
    int64_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int raw = 0;
        if (cudaDeviceGetAttribute(&raw, cudaDevAttrL2CacheSize, dev) != cudaSuccess || raw <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = (int64_t) raw;
        }
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? v : 0;
}

inline int64_t cuda_persisting_l2_max_bytes(int ordinal = -1) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    static std::atomic<int64_t> cached[kMaxCachedCudaOrdinals] = {};
    const int dev = cuda_resolve_ordinal(ordinal);
    int64_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int raw = 0;
        if (cudaDeviceGetAttribute(&raw, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || raw <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = (int64_t) raw;
        }
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? v : 0;
#else
    (void) ordinal;
    return 0;
#endif
}

inline int64_t cuda_access_policy_max_window_bytes(int ordinal = -1) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    static std::atomic<int64_t> cached[kMaxCachedCudaOrdinals] = {};
    const int dev = cuda_resolve_ordinal(ordinal);
    int64_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int raw = 0;
        if (cudaDeviceGetAttribute(&raw, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess || raw <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = (int64_t) raw;
        }
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? v : 0;
#else
    (void) ordinal;
    return 0;
#endif
}

inline bool cuda_set_stream_l2_persistence(cudaStream_t stream, const void* base_ptr, uint64_t num_bytes,
                                           float hit_ratio = 1.0f, uint64_t* out_win_bytes = nullptr) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    if (out_win_bytes != nullptr) *out_win_bytes = 0;
    if (base_ptr == nullptr || num_bytes == 0) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    const int dev = cuda_resolve_ordinal(-1);
    const int64_t l2 = cuda_l2_bytes(dev);
    const int64_t max_persist = cuda_persisting_l2_max_bytes(dev);
    const int64_t max_win = cuda_access_policy_max_window_bytes(dev);
    if (l2 <= 0 || max_persist <= 0 || max_win <= 0) return false;

    static std::atomic<int> pool_state[kMaxCachedCudaOrdinals] = {};
    static std::atomic<size_t> pool_bytes[kMaxCachedCudaOrdinals] = {};
    int st = pool_state[dev].load(std::memory_order_acquire);
    while (st <= 0) {
        if (st == 0) {
            int expected = 0;
            if (pool_state[dev].compare_exchange_strong(expected, -1, std::memory_order_acq_rel)) {
                const size_t target = (size_t) std::min<int64_t>(max_persist, (l2 * 2) / 3);
                size_t cur = 0;
                if (cudaDeviceGetLimit(&cur, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur >= target) {
                    pool_bytes[dev].store(cur, std::memory_order_relaxed);
                    st = 1;
                } else if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target) == cudaSuccess) {
                    pool_bytes[dev].store(target, std::memory_order_relaxed);
                    st = 1;
                } else {
                    (void) cudaGetLastError();
                    st = 2;
                }
                pool_state[dev].store(st, std::memory_order_release);
                break;
            }
            st = expected;
        }
        if (st == -1) {
            std::this_thread::yield();
            st = pool_state[dev].load(std::memory_order_acquire);
        }
    }
    if (st != 1) return false;

    const size_t set_aside = pool_bytes[dev].load(std::memory_order_relaxed);
    const uint64_t win_bytes = std::min<uint64_t>(num_bytes, (uint64_t) max_win);
    const float cap_ratio =
        (double) win_bytes > (double) set_aside ? (float) ((double) set_aside / (double) win_bytes) : 1.0f;
    const float eff_ratio = std::clamp(hit_ratio * cap_ratio, 0.01f, 1.0f);

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = (size_t) win_bytes;
    attr.accessPolicyWindow.hitRatio = eff_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (out_win_bytes != nullptr) *out_win_bytes = win_bytes;
    return true;
#else
    (void) stream;
    (void) base_ptr;
    (void) num_bytes;
    (void) hit_ratio;
    if (out_win_bytes != nullptr) *out_win_bytes = 0;
    return false;
#endif
}

inline bool cuda_set_stream_l2_normal_window(cudaStream_t stream, const void* base_ptr, uint64_t win_bytes) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    if (base_ptr == nullptr || win_bytes == 0) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    const int64_t max_win = cuda_access_policy_max_window_bytes(-1);
    const uint64_t clamped = max_win > 0 ? std::min<uint64_t>(win_bytes, (uint64_t) max_win) : win_bytes;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = (size_t) clamped;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    (void) stream;
    (void) base_ptr;
    (void) win_bytes;
    return false;
#endif
}

inline void cuda_reset_stream_l2_persistence(cudaStream_t stream) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
    }
#else
    (void) stream;
#endif
}

}  // namespace basalt::kernels
#endif
