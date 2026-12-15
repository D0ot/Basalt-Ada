// src/core/device.cu - the CUDA side of the runtime core.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/platform/dynlib.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace basalt::core {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw CudaError(std::string(what) + ": " + cudaGetErrorString(e), (int) e);
    }
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
__global__ void poison_kernel(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}

// Scalar-only register-resident BF16->FP32 m16n8k16 throughput probe (0 B local stack, 0 B shared memory).
// Four independent accumulator quads per warp hide MMA pipeline latency to distinguish unlocked 2x FP32-acc
// Tensor Core rate (~1.85-2.15 TFLOPS/SM on sm_89) from stock GeForce 1x driver cap (~0.95-1.15 TFLOPS/SM).
__global__ void __launch_bounds__(256, 2)
bf16_fp32_mma_probe_kernel(float* __restrict__ sink, int iters, uint32_t seed_a, uint32_t seed_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Keep all packed BF16 pairs in normal finite [0.5, 1.25] range (never XOR exponent bits with FP16
    // constants like 0x3c00, which would clear BF16 exponent bits into 2^-120 and underflow products to 0.0f).
    const uint32_t lane_tweak = (uint32_t) (threadIdx.x & 0x1fu) * 0x00010001u;
    const uint32_t a0 = seed_a ^ lane_tweak;               // ~1.000..1.242 in BF16 when seed_a = 0x3f803f80u
    const uint32_t a1 = 0x3f403f40u ^ lane_tweak;          // ~0.750..0.992 in BF16
    const uint32_t a2 = 0x3f203f20u ^ lane_tweak;          // ~0.625..0.746 in BF16
    const uint32_t a3 = 0x3f003f00u ^ lane_tweak;          // ~0.500..0.621 in BF16
    const uint32_t b0 = seed_b ^ lane_tweak;
    const uint32_t b1 = 0x3f403f40u ^ ((lane_tweak >> 1) & 0x007f007fu);

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.1f, d11 = 0.1f, d12 = 0.1f, d13 = 0.1f;
    float d20 = 0.2f, d21 = 0.2f, d22 = 0.2f, d23 = 0.2f;
    float d30 = 0.3f, d31 = 0.3f, d32 = 0.3f, d33 = 0.3f;

    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                     : "r"(a1), "r"(a2), "r"(a3), "r"(a0), "r"(b1), "r"(b0));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d20), "+f"(d21), "+f"(d22), "+f"(d23)
                     : "r"(a2), "r"(a3), "r"(a0), "r"(a1), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d30), "+f"(d31), "+f"(d32), "+f"(d33)
                     : "r"(a3), "r"(a0), "r"(a1), "r"(a2), "r"(b1), "r"(b0));
    }

    const float acc = (d00 + d01 + d02 + d03) + (d10 + d11 + d12 + d13) +
                      (d20 + d21 + d22 + d23) + (d30 + d31 + d32 + d33);
    if (sink != nullptr && iters < 0 && blockIdx.x == 0) {
        sink[threadIdx.x] = acc;
    }
#else
    (void) sink; (void) iters; (void) seed_a; (void) seed_b;
#endif
}

}  // namespace

namespace {
std::atomic<int> g_plan_device{-1};   // plan_sms_device
std::atomic<int> g_plan_sms[64];      // per ordinal, 0 until read
}  // namespace

void plan_sms_device(int ordinal) { g_plan_device.store(ordinal, std::memory_order_relaxed); }

int plan_sms(int ordinal) {
    int dev = g_plan_device.load(std::memory_order_relaxed);
    if (dev < 0) dev = ordinal;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    int v = g_plan_sms[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        g_plan_sms[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

int device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count < 0 ? 0 : count;
}

bool device_summary(int ordinal, std::string& name, std::string& detail) {
    cudaDeviceProp p{};
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "compute capability %d.%d, %.1f GiB", p.major, p.minor,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
    name = p.name;
    detail = buf;
    return true;
}

bool device_pci_bus_id(int ordinal, std::string& id) {
    char buf[64] = {};
    if (ordinal < 0 || cudaDeviceGetPCIBusId(buf, sizeof buf, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    id = buf;
    return true;
}

DeviceRates device_rates(int ordinal) {
    DeviceRates r;
    std::string bus;
    int sms = 0;
    if (!device_pci_bus_id(ordinal, bus) || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return r;
    }
    const platform::DynLib lib = platform::DynLib::open_nvml();
    if (!lib) return r;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto gen = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetMaxPcieLinkGeneration");
    const auto width = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
    const auto clk = lib.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetMaxClockInfo");
    if (!init || !by_bus || init() != 0) return r;
    void* h = nullptr;
    unsigned g = 0, w = 0, mhz = 0;
    if (by_bus(bus.c_str(), &h) == 0) {
        // per lane and direction, after line encoding: 8b/10b to generation 2, 128b/130b from generation 3 on
        static constexpr double kLaneBytes[] = {0, 0.25e9, 0.5e9, 0.985e9, 1.969e9, 3.938e9, 7.877e9};
        if (gen && width && gen(h, &g) == 0 && width(h, &w) == 0 && g >= 1 && g <= 6) r.link_bytes = kLaneBytes[g] * w;
        if (clk && clk(h, 1 /* NVML_CLOCK_SM */, &mhz) == 0) r.sm_hz = (double) sms * mhz * 1e6;
    }
    if (shut) shut();
    return r;
}

namespace {

std::string device_fault(const char* call, cudaError_t e, int ordinal) {
    return std::string(call) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + "), device " +
           std::to_string(ordinal) + " of " + std::to_string(device_count());
}

}  // namespace

bool device_memory(int ordinal, uint64_t& free_bytes, uint64_t& total_bytes, std::string& why) {
    int prev = 0;
    cudaError_t e = cudaGetDevice(&prev);
    const int at = ordinal < 0 ? prev : ordinal;
    const char* call = "cudaGetDevice";
    if (e == cudaSuccess && ordinal >= 0 && ordinal != prev) {
        call = "cudaSetDevice";
        e = cudaSetDevice(ordinal);
    }
    size_t f = 0, t = 0;
    if (e == cudaSuccess) {
        call = "cudaMemGetInfo";
        e = basalt::core::gpu_mem_info(&f, &t);
        if (ordinal >= 0 && ordinal != prev) cudaSetDevice(prev);
    }
    if (e != cudaSuccess) {
        why = device_fault(call, e, at);
        cudaGetLastError();
        return false;
    }
    free_bytes = f;
    total_bytes = t;
    return true;
}

bool devices_allocate(const std::vector<int>& ordinals, std::string& why) {
    for (int ordinal : ordinals) {
        uint64_t f = 0, t = 0;
        if (!device_memory(ordinal, f, t, why)) return false;
        int prev = 0;
        cudaGetDevice(&prev);
        const int d = ordinal < 0 ? prev : ordinal;
        void* p = nullptr;
        cudaError_t e = d == prev ? cudaSuccess : cudaSetDevice(d);
        if (e == cudaSuccess) {
            e = cudaMalloc(&p, 1ull << 20);
            if (e == cudaSuccess) cudaFree(p);
            if (d != prev) cudaSetDevice(prev);
        }
        if (e != cudaSuccess) {
            why = device_fault("cudaMalloc of 1 MiB", e, d);
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

double device_h2d_gbps(int ordinal) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kCopies = 6;
    int prev = 0;
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(ordinal) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    void* host = nullptr;
    void* dev = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t ev[kCopies + 1] = {};
    bool ok = cudaHostAlloc(&host, kBytes, cudaHostAllocPortable) == cudaSuccess;
    ok = ok && cudaMalloc(&dev, kBytes) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess;
    for (cudaEvent_t& e : ev) ok = ok && cudaEventCreate(&e) == cudaSuccess;
    double best = 0;
    if (ok) {
        cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, st);   // the copy engine and the link up
        cudaStreamSynchronize(st);
        cudaEventRecord(ev[0], st);
        for (int i = 0; i < kCopies; ++i) {
            cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, st);
            cudaEventRecord(ev[i + 1], st);
        }
        if (cudaEventSynchronize(ev[kCopies]) == cudaSuccess)
            for (int i = 0; i < kCopies; ++i) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, ev[i], ev[i + 1]) == cudaSuccess && ms > 0.01f)
                    best = std::max(best, (double) kBytes / ((double) ms * 1e-3) / 1e9);
            }
    }
    for (cudaEvent_t e : ev)
        if (e) cudaEventDestroy(e);
    if (st) cudaStreamDestroy(st);
    if (dev) cudaFree(dev);
    if (host) cudaFreeHost(host);
    cudaGetLastError();
    cudaSetDevice(prev);
    return best;
}

}  // namespace basalt::core


namespace basalt::core {

std::string device_code_error() {
    // every .cu of the engine is compiled for the same CMAKE_CUDA_ARCHITECTURES, so this kernel stands for all
    cudaFuncAttributes a{};
    const cudaError_t e = cudaFuncGetAttributes(&a, poison_kernel);
    if (e == cudaSuccess) return {};
    cudaGetLastError();
    return cudaGetErrorString(e);
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        throw CudaError("no CUDA device is present; this build needs an NVIDIA GPU of compute capability " + cuda_cc_dotted(), -1);
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(cudaSetDevice(ordinal), "cudaSetDevice");

    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ordinal), "cudaGetDeviceProperties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multiProcessorCount;
    d.l2_cache_bytes = p.l2CacheSize;

    size_t free_b = 0, total_b = 0;
    check(basalt::core::gpu_mem_info(&free_b, &total_b), "cudaMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    check(cudaDriverGetVersion(&d.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&d.runtime_version), "cudaRuntimeGetVersion");

    // The binary holds code for one compute capability only; a card of another compute capability is refused here rather than failing
    // at its first kernel launch.
    if (!cuda_cc_is_ours(d.cc_major, d.cc_minor)) {
        throw CudaError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) + "." +
                            std::to_string(d.cc_minor) + "; this build needs an NVIDIA GPU of compute capability " +
                            cuda_cc_dotted(),
                        -1);
    }
    return d;
}

Bf16MmaProbe probe_bf16_fp32_mma(int ordinal) {
    Bf16MmaProbe out;
    const DeviceInfo d = device_info(ordinal);
    if (d.cc_major < 8 || d.multi_processor_count <= 0) return out;

#if BASALT_CUDA_CC >= 80
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    struct ProbeGuard {
        float* sink = nullptr;
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
        ~ProbeGuard() {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            if (sink) cudaFree(sink);
        }
    } guard;
    if (cudaMalloc(&guard.sink, 256 * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return out;
    }
    if (cudaEventCreate(&guard.ev0) != cudaSuccess || cudaEventCreate(&guard.ev1) != cudaSuccess) {
        cudaGetLastError();
        return out;
    }

    const unsigned blocks = (unsigned) (d.multi_processor_count * 2);
    const unsigned threads = 256;   // 8 warps/CTA -> 16 warps/SM across all 4 warp schedulers
    const int warmup_iters = 4096;
    const int timed_iters = 32768;
    const double warps = (double) blocks * (double) (threads / 32);
    const double total_flops = warps * (double) timed_iters * 4.0 * 4096.0;

    auto measure_once = [&](int w_iters) -> float {
        if (w_iters > 0) {
            bf16_fp32_mma_probe_kernel<<<blocks, threads>>>(guard.sink, w_iters, 0x3f803f80u, 0x3f803f80u);
            check(cudaGetLastError(), "probe warmup launch");
        }
        check(cudaEventRecord(guard.ev0), "probe event start");
        bf16_fp32_mma_probe_kernel<<<blocks, threads>>>(guard.sink, timed_iters, 0x3f803f80u, 0x3f803f80u);
        check(cudaGetLastError(), "probe timed launch");
        check(cudaEventRecord(guard.ev1), "probe event stop");
        check(cudaEventSynchronize(guard.ev1), "probe event sync");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, guard.ev0, guard.ev1), "probe elapsed");
        return ms;
    };

    float best_ms = measure_once(warmup_iters);
    // Headless or iGPU-desktop RTX 4070 cards idle at P8 (~210 MHz) and can take 25-45 ms for Ada DVFS to ramp
    // to P0 boost (~2.47 GHz). If Pass 1 falls below the sm_89 2x threshold, sustain ~55 ms of MMA load and re-time.
    if (d.cc_major == 8 && d.cc_minor == 9 && best_ms > 0.0f) {
        const double pass1_per_sm = ((total_flops / ((double) best_ms * 1e-3)) / 1e12) / (double) d.multi_processor_count;
        if (pass1_per_sm < 1.40) {
            float ramp_ms = 0.0f;
            for (int r = 0; r < 8 && ramp_ms < 55.0f; ++r) {
                check(cudaEventRecord(guard.ev0), "probe ramp start");
                bf16_fp32_mma_probe_kernel<<<blocks, threads>>>(guard.sink, 65536, 0x3f803f80u, 0x3f803f80u);
                check(cudaGetLastError(), "probe ramp launch");
                check(cudaEventRecord(guard.ev1), "probe ramp stop");
                check(cudaEventSynchronize(guard.ev1), "probe ramp sync");
                float step_ms = 0.0f;
                check(cudaEventElapsedTime(&step_ms, guard.ev0, guard.ev1), "probe ramp elapsed");
                ramp_ms += step_ms;
            }
            const float retry_ms = measure_once(0);
            if (retry_ms > 0.0f && retry_ms < best_ms) best_ms = retry_ms;
        }
    }

    if (best_ms > 0.0f) {
        out.supported = true;
        out.ms = (double) best_ms;
        out.tflops = (total_flops / ((double) best_ms * 1e-3)) / 1e12;
        out.tflops_per_sm = out.tflops / (double) d.multi_processor_count;
        if (d.cc_major == 8 && d.cc_minor == 9) {
            out.unlocked_2x = (out.tflops_per_sm >= 1.40);
        }
    }
#endif
    return out;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    // One allocation for the whole region.  cudaMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(cudaMalloc(&base_, (size_t) bytes), "cudaMalloc");
    if (poison_) {
        const int threads = 256;
        const uint64_t n = bytes / sizeof(float);
        const uint64_t blocks = (n + threads - 1) / threads;
        // gridDim.x is 32-bit, so a large region needs a loop.  12 GB of floats is 3e9 elements = 1.2e7
        // blocks, which fits, but the loop keeps it correct for any size rather than for today's sizes.
        const uint64_t max_blocks = 0x7FFFFFFFull;
        for (uint64_t b = 0; b < blocks; b += max_blocks) {
            const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
            poison_kernel<<<(unsigned) chunk, threads>>>((float*) base_ + b * threads, n - b * threads);
            check(cudaGetLastError(), "poison_kernel");
        }
        check(cudaDeviceSynchronize(), "poison sync");
    }
}

DeviceArena::~DeviceArena() {
    if (base_) cudaFree(base_);          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the memory plan did not close",
                      (unsigned long long) bytes, (unsigned long long) start, (unsigned long long) align,
                      (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace basalt::core
