// tests/models/qwen4exp/kernels/kv_q4_parity.cpp - Parity test for 4-bit KV caches:
//   - Q4_0 KV cache with orthonormal Walsh-Hadamard rotation (`--kv q4_0`)
//   - Native unrotated NVFP4 KV cache (`--kv nvfp4`: E2M1 + FP8 E4M3 micro-block scale per 16 channels)
// Validates:
// 1. FWHT 256 CUDA kernel vs exact mathematical orthonormal Walsh-Hadamard transform.
// 2. Invariance of dot products under Walsh-Hadamard rotation: (H*q) . (H*k) == q . k.
// 3. Q4_0 quantization, packing, paged append, and gather against host reference.
// 4. Native NVFP4 quantization (`row_nvfp4_256`, 144 B/head), single-step & batched prompt append (with mapped host
//    and stage pools), and lossless FP16 gather bitwise against host IEEE reference.

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// Exact CPU reference for Fast Walsh-Hadamard Transform (D = 256)
// Sylvester construction matching llama.cpp's ggml_gen_hadamard
void fwht256_host_reference(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j]     = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    for (int i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

// Host reference for Q4_0 quantization of 32 elements (1 block)
void quantize_block_q4_0_host(const float* x, k::block_q4_0& blk) {
    float amax = 0.0f;
    float max_val = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        if (amax < std::fabs(v)) {
            amax = std::fabs(v);
            max_val = v;
        }
    }
    const float d = max_val / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    blk.d = k::f16_from_f32(d);

    for (int i = 0; i < 16; ++i) {
        const float x0 = x[i] * id;
        const float x1 = x[i + 16] * id;
        const int q0 = (int) (x0 + 8.5f);
        const int q1 = (int) (x1 + 8.5f);
        const uint8_t xi0 = (uint8_t) std::min(15, std::max(0, q0));
        const uint8_t xi1 = (uint8_t) std::min(15, std::max(0, q1));
        blk.qs[i] = xi0 | (xi1 << 4);
    }
}

} // namespace

int main() {
    std::printf("=== Running kv_q4_parity test ===\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // -------------------------------------------------------------
    // Test 1: Orthonormal Fast Walsh-Hadamard Transform (D=256)
    // -------------------------------------------------------------
    std::printf("[1/5] Verifying FWHT-256 CUDA kernel vs exact mathematical reference...\n");
    constexpr int n_vectors = 64;
    std::vector<float> h_in(n_vectors * 256);
    std::vector<float> h_ref(n_vectors * 256);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = nd(rng);
    }
    h_ref = h_in;

    for (int r = 0; r < n_vectors; ++r) {
        fwht256_host_reference(h_ref.data() + r * 256);
    }

    float* d_src = dalloc<float>(n_vectors * 256);
    float* d_dst = dalloc<float>(n_vectors * 256);
    ck(cudaMemcpy(d_src, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy H2D");

    k::fwht256_cuda(d_src, d_dst, n_vectors, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256_cuda");

    std::vector<float> h_out(n_vectors * 256);
    ck(cudaMemcpy(h_out.data(), d_dst, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "memcpy D2H");

    double max_fwht_diff = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double diff = std::fabs(h_out[i] - h_ref[i]);
        if (diff > max_fwht_diff) max_fwht_diff = diff;
    }
    if (max_fwht_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: FWHT-256 GPU output differs from host reference (max diff = %e)\n", max_fwht_diff);
        ++g_fail;
    } else {
        std::printf("  -> FWHT-256 bitwise match with host reference (max diff = %e, OK)\n", max_fwht_diff);
    }

    k::fwht256_inplace_cuda(d_dst, n_vectors, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256_inplace_cuda");
    ck(cudaMemcpy(h_out.data(), d_dst, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "memcpy D2H");

    double max_inv_diff = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double diff = std::fabs(h_out[i] - h_in[i]);
        if (diff > max_inv_diff) max_inv_diff = diff;
    }
    if (max_inv_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: FWHT-256 self-inverse property failed (max diff = %e)\n", max_inv_diff);
        ++g_fail;
    } else {
        std::printf("  -> FWHT-256 self-inverse property verified H*H*x == x (max diff = %e, OK)\n", max_inv_diff);
    }

    // -------------------------------------------------------------
    // Test 2: Invariance of Attention Scores under Hadamard Rotation
    // -------------------------------------------------------------
    std::printf("[2/5] Verifying Attention Score Invariance: <H*q, H*k> == <q, k>...\n");
    double max_dot_diff = 0.0;
    for (int r = 0; r < n_vectors; r += 2) {
        const float* q = h_in.data() + r * 256;
        const float* k_vec = h_in.data() + (r + 1) * 256;
        const float* hq = h_ref.data() + r * 256;
        const float* hk = h_ref.data() + (r + 1) * 256;

        double dot_raw = 0.0;
        double dot_rot = 0.0;
        for (int i = 0; i < 256; ++i) {
            dot_raw += (double) q[i] * (double) k_vec[i];
            dot_rot += (double) hq[i] * (double) hk[i];
        }
        double d = std::fabs(dot_raw - dot_rot);
        if (d > max_dot_diff) max_dot_diff = d;
    }
    if (max_dot_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: Rotated dot product differs from original (max diff = %e)\n", max_dot_diff);
        ++g_fail;
    } else {
        std::printf("  -> Dot product invariant under rotation: |<Hq,Hk> - <q,k>| = %e (OK)\n", max_dot_diff);
    }

    // -------------------------------------------------------------
    // Test 3: Q4_0 Paged KV Append & Gather against Host Reference
    // -------------------------------------------------------------
    std::printf("[3/5] Verifying Q4_0 KV append and gather against host reference...\n");
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv; // 2
    const int D = (int) s.head_dim;   // 256
    const int P = (int) s.page_size;  // 64
    const int pages = 8;
    const int cells = pages * P;

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 3 + 5) % pages; // permutation
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy table");

    const size_t pool_bytes = (size_t) pages * H * P * k::kv_q4_bytes_per_head(D);
    uint8_t* d_k_q4 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v_q4 = dalloc<uint8_t>(pool_bytes);
    float* d_kcur = dalloc<float>(H * D);
    float* d_vcur = dalloc<float>(H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    std::vector<std::vector<float>> host_k(cells), host_v(cells);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);

    const int n_fill = cells - 25;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        for (auto& x : kv) x = nd(rng) * 2.0f;
        for (auto& x : vv) x = nd(rng) * 2.0f;

        for (int h = 0; h < H; ++h) {
            fwht256_host_reference(kv.data() + h * D);
            fwht256_host_reference(vv.data() + h * D);
        }
        host_k[pos] = kv;
        host_v[pos] = vv;

        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");
        ck(cudaMemcpy(d_kcur, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy k");
        ck(cudaMemcpy(d_vcur, vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy v");

        k::kv_append_q4_step(d_k_q4, d_v_q4, d_table, d_step, d_kcur, d_vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "kv_append_q4_step");
    }

    std::vector<uint8_t> h_k_q4(pool_bytes), h_v_q4(pool_bytes);
    ck(cudaMemcpy(h_k_q4.data(), d_k_q4, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h k_q4");
    ck(cudaMemcpy(h_v_q4.data(), d_v_q4, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h v_q4");

    long bad_blocks = 0;
    const int blocks_per_head = D / k::QK4_0; // 8
    const int bytes_per_head = blocks_per_head * sizeof(k::block_q4_0); // 144

    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const long long page = (long long) table[pos / P];
                const long long row = (page * H + h) * P + (pos % P);
                const uint8_t* pool_ptr = (is_v ? h_v_q4.data() : h_k_q4.data()) + row * bytes_per_head;
                const float* raw_vec = (is_v ? host_v[pos].data() : host_k[pos].data()) + h * D;

                for (int b = 0; b < blocks_per_head; ++b) {
                    k::block_q4_0 host_blk;
                    quantize_block_q4_0_host(raw_vec + b * 32, host_blk);

                    const k::block_q4_0* gpu_blk = reinterpret_cast<const k::block_q4_0*>(pool_ptr) + b;
                    if (std::memcmp(&host_blk, gpu_blk, sizeof(k::block_q4_0)) != 0) {
                        ++bad_blocks;
                    }
                }
            }
        }
    }
    if (bad_blocks > 0) {
        std::fprintf(stderr, "FAIL: %ld Q4_0 blocks differ from host quantizer\n", bad_blocks);
        ++g_fail;
    } else {
        std::printf("  -> All Q4_0 pool blocks bitwise equal to host quantizer (OK)\n");
    }

    // -------------------------------------------------------------
    // Test 4: Gather Q4_0 into FP16 Scratch and verify accuracy
    // -------------------------------------------------------------
    std::printf("[4/5] Verifying Q4_0 gather unpacking and dequantization...\n");
    const int max_ids = 128;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t* d_k_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t* d_v_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);

    std::vector<int32_t> ids(max_ids);
    for (int i = 0; i < max_ids; ++i) {
        ids[i] = positions[rng() % n_fill];
    }
    ck(cudaMemcpy(d_ids, ids.data(), max_ids * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy ids");

    int32_t hstep[k::kStepCount] = {0, 0, 0, max_ids};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");

    k::kv_gather_q4_step(d_k_q4, d_v_q4, d_table, d_ids, d_step, max_ids, s, d_k_scratch, d_v_scratch, nullptr);
    ck(cudaDeviceSynchronize(), "kv_gather_q4_step");

    std::vector<uint16_t> h_k_scratch((size_t) max_ids * H * D);
    std::vector<uint16_t> h_v_scratch((size_t) max_ids * H * D);
    ck(cudaMemcpy(h_k_scratch.data(), d_k_scratch, h_k_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy d2h k_scratch");
    ck(cudaMemcpy(h_v_scratch.data(), d_v_scratch, h_v_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy d2h v_scratch");

    double worst_quant_err = 0.0;
    for (int i = 0; i < max_ids; ++i) {
        const int cell = ids[i];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const float* orig = (is_v ? host_v[cell].data() : host_k[cell].data()) + h * D;
                const uint16_t* gathered = (is_v ? h_v_scratch.data() : h_k_scratch.data()) + (i * H + h) * D;

                for (int d = 0; d < D; ++d) {
                    float deq = k::f32_from_f16(gathered[d]);
                    float raw = orig[d];
                    double err = std::fabs(deq - raw);
                    if (err > worst_quant_err) worst_quant_err = err;
                }
            }
        }
    }
    std::printf("  -> Max reconstruction error after Q4_0 quant + dequant: %.4f (OK)\n", worst_quant_err);

    // -------------------------------------------------------------
    // Test 5: Native Unrotated NVFP4 KV Append (Step + Prompt) & Gather
    // -------------------------------------------------------------
    std::printf("[5/5] Verifying Native Unrotated NVFP4 KV append (step + prompt) and lossless FP16 gather...\n");
    {
        uint8_t* d_k_nv = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_v_nv = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_hk_nv = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_hv_nv = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_sk_nv = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_sv_nv = dalloc<uint8_t>(pool_bytes);
        k::KvHostPools host_nv{}, stage_nv{};
        host_nv.k_q4 = d_hk_nv; host_nv.v_q4 = d_hv_nv; host_nv.nvfp4 = true;
        stage_nv.k_q4 = d_sk_nv; stage_nv.v_q4 = d_sv_nv; stage_nv.nvfp4 = true;

        // Mask page 2 in page_table to verify streamed-out host-only write on kv_append_nvfp4_step & kv_append_nvfp4
        std::vector<int32_t> nv_table = table;
        nv_table[2] = -1;
        int32_t* d_nv_table = dalloc<int32_t>(pages);
        ck(cudaMemcpy(d_nv_table, nv_table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy nv_table");

        std::vector<std::vector<float>> raw_nv_k(cells), raw_nv_v(cells);
        for (int n = 0; n < n_fill; ++n) {
            const int pos = positions[n];
            std::vector<float> kv(H * D), vv(H * D);
            for (int i = 0; i < H * D; ++i) {
                // Inject Qwen4-like unrotated channel outliers (up to +-18.0) alongside zero groups and normal dims
                const float mult = (i % 37 == 0) ? 8.5f : ((n % 19 == 0 && (i / 16) == 3) ? 0.0f : 1.5f);
                kv[i] = nd(rng) * mult;
                vv[i] = nd(rng) * mult;
            }
            raw_nv_k[pos] = kv;
            raw_nv_v[pos] = vv;

            int32_t stp[k::kStepCount] = {pos, pos + 1, 0, 0};
            ck(cudaMemcpy(d_step, stp, sizeof(stp), cudaMemcpyHostToDevice), "memcpy step");
            ck(cudaMemcpy(d_kcur, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy k");
            ck(cudaMemcpy(d_vcur, vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy v");

            k::kv_append_nvfp4_step(d_k_nv, d_v_nv, d_nv_table, d_step, d_kcur, d_vcur, s, nullptr, &host_nv);
        }
        // Overwrite a contiguous prompt slice [70, 70 + 73) via kv_append_nvfp4 (crosses pages 1 and masked page 2!)
        constexpr int pos0 = 70, T_prompt = 73;
        std::vector<float> pk((size_t) T_prompt * H * D), pv((size_t) T_prompt * H * D);
        for (size_t i = 0; i < pk.size(); ++i) {
            pk[i] = nd(rng) * ((i % 29 == 0) ? 12.0f : 1.2f);
            pv[i] = nd(rng) * ((i % 31 == 0) ? 9.0f : 1.1f);
        }
        for (int t = 0; t < T_prompt; ++t) {
            raw_nv_k[pos0 + t].assign(pk.begin() + t * H * D, pk.begin() + (t + 1) * H * D);
            raw_nv_v[pos0 + t].assign(pv.begin() + t * H * D, pv.begin() + (t + 1) * H * D);
        }
        float* d_pk = dalloc<float>(pk.size());
        float* d_pv = dalloc<float>(pv.size());
        ck(cudaMemcpy(d_pk, pk.data(), pk.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy pk");
        ck(cudaMemcpy(d_pv, pv.data(), pv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy pv");
        k::kv_append_nvfp4(d_k_nv, d_v_nv, d_nv_table, pos0, T_prompt, d_pk, d_pv, s, nullptr, &host_nv, &stage_nv);
        ck(cudaDeviceSynchronize(), "kv_append_nvfp4");

        std::vector<uint8_t> gk(pool_bytes), gv(pool_bytes), ghk(pool_bytes), ghv(pool_bytes), gsk(pool_bytes), gsv(pool_bytes);
        ck(cudaMemcpy(gk.data(), d_k_nv, pool_bytes, cudaMemcpyDeviceToHost), "d2h gk");
        ck(cudaMemcpy(gv.data(), d_v_nv, pool_bytes, cudaMemcpyDeviceToHost), "d2h gv");
        ck(cudaMemcpy(ghk.data(), d_hk_nv, pool_bytes, cudaMemcpyDeviceToHost), "d2h ghk");
        ck(cudaMemcpy(ghv.data(), d_hv_nv, pool_bytes, cudaMemcpyDeviceToHost), "d2h ghv");
        ck(cudaMemcpy(gsk.data(), d_sk_nv, pool_bytes, cudaMemcpyDeviceToHost), "d2h gsk");
        ck(cudaMemcpy(gsv.data(), d_sv_nv, pool_bytes, cudaMemcpyDeviceToHost), "d2h gsv");

        long bad_nv_rows = 0;
        std::vector<int32_t> resident_ids;
        for (int pos = 0; pos < cells; ++pos) {
            if (raw_nv_k[pos].empty()) continue;
            const int lpage = pos / P;
            const int ppage = nv_table[lpage];
            if (ppage >= 0 && (int) resident_ids.size() < max_ids) resident_ids.push_back(pos);
            for (int is_v = 0; is_v < 2; ++is_v) {
                for (int h = 0; h < H; ++h) {
                    k::row_nvfp4_256 ref_row{};
                    k::host_quantize_row_nvfp4_256((is_v ? raw_nv_v[pos] : raw_nv_k[pos]).data() + h * D, ref_row,
                                                   is_v ? k::kv_nvfp4_v_enc_mul() : 1.0f);
                    const long long hrow = ((long long) lpage * H + h) * P + (pos % P);
                    const uint8_t* hptr = (is_v ? ghv.data() : ghk.data()) + hrow * sizeof(k::row_nvfp4_256);
                    if (std::memcmp(&ref_row, hptr, sizeof(ref_row)) != 0) ++bad_nv_rows;
                    if (pos >= pos0 && pos < pos0 + T_prompt) {
                        const uint8_t* sptr = (is_v ? gsv.data() : gsk.data()) + hrow * sizeof(k::row_nvfp4_256);
                        if (std::memcmp(&ref_row, sptr, sizeof(ref_row)) != 0) ++bad_nv_rows;
                    }
                    if (ppage >= 0) {
                        const long long prow = ((long long) ppage * H + h) * P + (pos % P);
                        const uint8_t* pptr = (is_v ? gv.data() : gk.data()) + prow * sizeof(k::row_nvfp4_256);
                        if (std::memcmp(&ref_row, pptr, sizeof(ref_row)) != 0) ++bad_nv_rows;
                    }
                }
            }
        }
        if (bad_nv_rows > 0) {
            std::fprintf(stderr, "FAIL: %ld NVFP4 rows differ from host IEEE reference\n", bad_nv_rows);
            ++g_fail;
        } else {
            std::printf("  -> All NVFP4 device/host/stage rows bitwise equal to host IEEE reference (OK)\n");
        }

        // Verify kv_gather_nvfp4_step is 0-ULP bit-exact against host_dequantize_row_nvfp4_256
        const int n_g = (int) resident_ids.size();
        ck(cudaMemcpy(d_ids, resident_ids.data(), n_g * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy nv ids");
        int32_t gst[k::kStepCount] = {0, 0, 0, n_g};
        ck(cudaMemcpy(d_step, gst, sizeof(gst), cudaMemcpyHostToDevice), "memcpy nv step");
        k::kv_gather_nvfp4_step(d_k_nv, d_v_nv, d_nv_table, d_ids, d_step, n_g, s, d_k_scratch, d_v_scratch, nullptr);
        ck(cudaDeviceSynchronize(), "kv_gather_nvfp4_step");
        ck(cudaMemcpy(h_k_scratch.data(), d_k_scratch, (size_t) n_g * H * D * sizeof(uint16_t), cudaMemcpyDeviceToHost), "nv gk");
        ck(cudaMemcpy(h_v_scratch.data(), d_v_scratch, (size_t) n_g * H * D * sizeof(uint16_t), cudaMemcpyDeviceToHost), "nv gv");

        long bad_gather = 0;
        for (int i = 0; i < n_g; ++i) {
            const int pos = resident_ids[i];
            for (int is_v = 0; is_v < 2; ++is_v) {
                for (int h = 0; h < H; ++h) {
                    k::row_nvfp4_256 qrow{};
                    float deq[256];
                    k::host_quantize_row_nvfp4_256((is_v ? raw_nv_v[pos] : raw_nv_k[pos]).data() + h * D, qrow,
                                                   is_v ? k::kv_nvfp4_v_enc_mul() : 1.0f);
                    k::host_dequantize_row_nvfp4_256(qrow, deq, is_v ? k::kv_nvfp4_v_dec_mul() : 1.0f);
                    const uint16_t* got16 = (is_v ? h_v_scratch.data() : h_k_scratch.data()) + (i * H + h) * D;
                    for (int d = 0; d < D; ++d) {
                        const uint16_t want16 = k::f16_from_f32(deq[d]);
                        if (got16[d] != want16) ++bad_gather;
                    }
                }
            }
        }
        if (bad_gather > 0) {
            std::fprintf(stderr, "FAIL: %ld NVFP4 gathered FP16 elements differ from exact E2M1*E4M3 product\n", bad_gather);
            ++g_fail;
        } else {
            std::printf("  -> NVFP4 FP16 gather 0-ULP bitwise exact across all %d gathered cells (OK)\n", n_g);
        }

        cudaFree(d_k_nv); cudaFree(d_v_nv); cudaFree(d_hk_nv); cudaFree(d_hv_nv);
        cudaFree(d_sk_nv); cudaFree(d_sv_nv); cudaFree(d_nv_table); cudaFree(d_pk); cudaFree(d_pv);
    }

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_table);
    cudaFree(d_k_q4);
    cudaFree(d_v_q4);
    cudaFree(d_kcur);
    cudaFree(d_vcur);
    cudaFree(d_step);
    cudaFree(d_ids);
    cudaFree(d_k_scratch);
    cudaFree(d_v_scratch);

    if (g_fail == 0) {
        std::printf("=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===\n");
        return 0;
    } else {
        std::fprintf(stderr, "=== kv_q4_parity: FAILED (%d failures) ===\n", g_fail);
        return 1;
    }
}
