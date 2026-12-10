#pragma once

#include "basalt/platform/env.hpp"

#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>

namespace basalt::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

inline bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline basalt::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively";
        return false;
    }
    return true;
}

inline bool proj_ok(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data != nullptr || (w->kind == WeightKind::Bf16InF32 && w->data != nullptr)) return true;
    err = "verify: " + name + " is neither served natively nor resident BF16";
    return false;
}

// The commit graph is two launches, its GDN part from 32 persistent blocks so it trickles beside the draft instead of
// filling the card
constexpr int kCommitBlocks = 32;
extern bool g_commit_async;
void note_fallback(const char* what, int a, int b);
// a batch window's GDN layers run the segmented split recurrence, where a one-row segment writes its state back in place
// and its commit is the conv history alone
inline bool batch_gdn_in_place(int64_t n_embd) {
#if BASALT_CUDA_CC >= 90
    return n_embd == 2048;
#else
    return n_embd == 2048 || n_embd == 2560 || n_embd == 5120;
#endif
}
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s);
void dense_proj_w(int bit, const WeightRef* w, const float* x_f32, const void* xq, float* y, int n_in, int n_out, int n, void* s);
double card_bandwidth(int dev);

// BASALT_HC8_ATTN_Q8 (default 1): fuse inline block_q8_1 activation quantization into hc8_up on Half-0 (GDN/QSA) and
// output_hc reads where mixed is immediately quantized to v_.xq_; set BASALT_HC8_ATTN_Q8=0 for zero-rebuild A/B checks.
inline bool hc8_inline_q8_enabled() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_bool("BASALT_HC8_ATTN_Q8", true);
    });
    return latch.get();
}

// BASALT_HC8_FFN_Q8 (default 1): fuse inline IEEE block_q8_1 quantization into the Half-1 MoE FFN read (hc8_up_q8
// or hc_fused_a3b, writing v_.nat_xq_). Set BASALT_HC8_FFN_Q8=0 to fall back to FP32 mixed + dm_route q8_1.
inline bool hc8_ffn_q8_enabled() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_bool("BASALT_HC8_FFN_Q8", true);
    });
    return latch.get();
}

// BASALT_DEC_MOE_GLUE (default 1): fuse CUDA0 VRAM group planning and peer/CPU ring publication into dec_moe_glue
// when Half-1 writes inline IEEE block_q8_1 rows; set BASALT_DEC_MOE_GLUE=0 to ablate dec_moe_glue independently
// while preserving Half-1 inline IEEE q8_1 (dm_route skips redundant re-quantization via DmRouteArgs::skip_xq).
inline bool dec_moe_glue_enabled() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_bool("BASALT_DEC_MOE_GLUE", true);
    });
    return latch.get();
}

}  // namespace basalt::core::verify_detail
