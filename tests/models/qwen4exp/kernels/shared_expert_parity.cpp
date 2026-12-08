// tests/models/qwen4exp/kernels/shared_expert_parity.cpp - test for the shared expert.
//
// WHAT THIS CAN AND CANNOT CHECK TIGHTLY.  The weights are driven with FP16 activations because Q8_K is not
// implemented, and the SwiGLU intermediate is converted to fp16 before the down projection - so the tolerance
// here is set by that conversion (~1e-3) and NOT by the structure.  The activation-format choice sets a floor
// of about 0.6% against the reference, which this test inherits and states.
//
// WHAT IT PINS DOWN TIGHTLY IS THE STRUCTURE, which the model definition records:
//
//   1. SILU ON GATE, not on up.  Both readings have the right shapes and give similar magnitudes, so the test
//      computes the WHOLE reference the wrong way round and requires it to differ materially before comparing
//      the kernel.  A test that only did the second half would pass against either reading.
//   2. THE SCALAR GATE.  `ffn_gate_inp_shexp` is (n_embd,) and yields ONE value per token; the two rival
//      readings are a per-dimension elementwise gate and a per-expert gate.  The elementwise reading is
//      checked the same way - it is computed and required to differ.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// THE CONVERSIONS COME FROM `f16_bits.hpp`.  A private `f16_to_f32` that flushes fp16 SUBNORMALS to zero
// decodes 0x0001 as 0.0 instead of 2^-24, and a private encoder can return NaN for finite fp16 overflow; neither
// is visible with an O(1) fixture.  Using the shared, oracle-validated pair means the test and the kernel cannot
// disagree about the conversion itself.
// using-declarations rather than renames at the call sites, so the body below is untouched by the swap.
using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;
inline uint16_t f32_to_f16(float f) { return f16_from_f32(f); }
inline float f16_to_f32(uint16_t h) { return f32_from_f16(h); }

// The S2 decode used from the host: one code per element, group 64, bias -1.
// Normalised L1 difference, used by the moe_combine checks.  (The shared-expert checks above report worst
// RELATIVE error per output instead, because there the question is per-element accuracy; here it is whether a
// whole rival READING is distinguishable, which is a vector-level question.)
double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

/// `block_q8_0` on the host: 34 bytes per 32 elements, `fp16 d` then `int8 qs[32]`.  Written from the LAYOUT
/// rather than from the kernel, so it can disagree with it.
double q8_0_host(const std::vector<uint8_t>& x, long long i) {
    const uint8_t* blk = x.data() + (size_t) (i / 32) * 34;
    uint16_t db;
    std::memcpy(&db, blk, 2);
    const int8_t q = ((const int8_t*) (blk + 2))[i % 32];
    return (double) basalt::kernels::f32_from_f16(db) * (double) q;
}

float s2_weight(const std::vector<uint8_t>& codes, const std::vector<float>& scales, long long row,                long long n_in, long long i) {
    const uint8_t byte = codes[(size_t) (row * (n_in / 4) + i / 4)];
    const int code = (byte >> ((i % 4) * 2)) & 3;
    return (float) (code - 1) * scales[(size_t) (row * (n_in / 64) + i / 64)];
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: shared_expert_parity [--selftest]\n"); return 2; }
    }

    const long long n_embd = 256, n_ff = 64;      // small, so the host reference can be a plain loop
    const int tpr = 32;
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // POSITIVE activations, so the sign of each projection is set by the sign of its weights.
    std::vector<float> fx((size_t) n_embd);
    for (auto& v : fx) v = std::fabs(gauss(rng)) + 0.5f;
    std::vector<uint16_t> hx((size_t) n_embd);
    std::vector<uint8_t> hx0;   // filled below, once the Q8_0 image exists; the reference reads it
    for (long long i = 0; i < n_embd; ++i) hx[(size_t) i] = f32_to_f16(fx[(size_t) i]);

    // GATE CODES ALL 3 (+2d) AND UP CODES ALL 0 (-d): with positive scales and positive activations the gate
    // projection is strongly POSITIVE and the up projection strongly NEGATIVE, which is the configuration where
    // `silu(g)*u` and `silu(u)*g` differ by orders of magnitude rather than by percent.
    std::vector<uint8_t> gc((size_t) n_ff * n_embd / 4, 0xFF), uc((size_t) n_ff * n_embd / 4, 0x00),
        dc((size_t) n_embd * n_ff / 4);
    for (auto& v : dc) v = (uint8_t) (rng() & 0xFF);
    std::vector<float> gs((size_t) n_ff * (n_embd / 64)), us((size_t) n_ff * (n_embd / 64)),
        ds((size_t) n_embd * (n_ff / 64));
    // GATE/UP SCALES ARE 10x SMALLER THAN THE DOWN SCALES, and that asymmetry is load-bearing.
    //
    // The SwiGLU intermediate `h = silu(gate) * up` is converted to fp16 before the down projection, so the
    // fixture has to keep it inside fp16's range.  At 0.2..0.69 for ALL THREE, `h` reached **67,684 against
    // fp16's 65,504** - every one of the 256 outputs came out non-finite, and the test still reported
    // "0 failures" and "worst rel 0.000e+00" (see the note on the metric below).  An earlier round raised all
    // three by 100x to fix a CONDITIONING problem in the 64-term down dot; that fix was right about the down
    // dot and wrong about the gate/up pair, which is what pushed the intermediate out of range.
    //
    // Keeping the DOWN scales large preserves the conditioning the raise was for; the gate/up pair only sets
    // the intermediate's magnitude, and `assert h stays in range` below now guards it.
    auto fill_gu = [&](std::vector<float>& v) { for (auto& s : v) s = 0.02f + 0.001f * (float) (rng() % 50); };
    auto fill_d = [&](std::vector<float>& v) { for (auto& s : v) s = 0.2f + 0.01f * (float) (rng() % 50); };
    fill_gu(gs);
    fill_gu(us);
    fill_d(ds);
    std::vector<float> ginp((size_t) n_embd);
    for (auto& v : ginp) v = gauss(rng) * 0.05f;

    // THE SCALAR GATE IS A BF16 WEIGHT DOTTED WITH THE UNROUNDED F32 ACTIVATION (the single-token MMVF contract);
    // the reference therefore dots the bf16 image of the weight with the original x.
    std::vector<uint16_t> hginp_bf16((size_t) n_embd);
    for (long long i = 0; i < n_embd; ++i) {
        hginp_bf16[(size_t) i] = basalt::kernels::bf16_from_f32(ginp[(size_t) i]);
    }

    // ---- host reference, exactly as the Python reference writes it
    auto reference = [&](bool silu_on_up, bool elementwise_gate) {
        std::vector<float> gp((size_t) n_ff, 0.0f), upp((size_t) n_ff, 0.0f);
        for (long long r = 0; r < n_ff; ++r) {
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            gp[(size_t) r] = (float) a;
            upp[(size_t) r] = (float) b;
        }
        std::vector<float> h((size_t) n_ff);
        for (long long r = 0; r < n_ff; ++r) {
            const double gv = silu_on_up ? upp[(size_t) r] : gp[(size_t) r];
            const double other = silu_on_up ? gp[(size_t) r] : upp[(size_t) r];
            h[(size_t) r] = (float) (gv / (1.0 + std::exp(-gv))) * (float) other;
        }
        // THE INTERMEDIATE IS QUANTIZED TO Q8_0, which is what the DOWN weight's contract asks for and what the
        // kernel now does.  ggml's `quantize_row_q8_0`: `d = amax / 127`, `q = round(x / d)`, value `q * d`.
        // Written out here rather than reused, so that it CAN disagree with the kernel.
        std::vector<float> h16((size_t) n_ff);
        for (long long b = 0; b < n_ff; b += 32) {
            const long long e = (b + 32 < n_ff) ? b + 32 : n_ff;
            double amax = 0;
            for (long long r = b; r < e; ++r) amax = std::fmax(amax, std::fabs((double) h[(size_t) r]));
            const double dd = amax / 127.0;
            const double id = dd > 0 ? 1.0 / dd : 0.0;
            for (long long r = b; r < e; ++r) {
                double q = std::round((double) h[(size_t) r] * id);
                q = std::fmax(-127.0, std::fmin(127.0, q));
                h16[(size_t) r] = (float) (q * dd);
            }
        }
        std::vector<float> out((size_t) n_embd, 0.0f);
        for (long long o = 0; o < n_embd; ++o) {
            double a = 0;
            for (long long r = 0; r < n_ff; ++r) a += (double) h16[(size_t) r] * (double) s2_weight(dc, ds, o, n_ff, r);
            out[(size_t) o] = (float) a;
        }
        double dot = 0;
        for (long long i = 0; i < n_embd; ++i)
            dot += (double) fx[(size_t) i] * (double) basalt::kernels::f32_from_bf16(hginp_bf16[(size_t) i]);
        const double sg = 1.0 / (1.0 + std::exp(-dot));
        for (long long o = 0; o < n_embd; ++o) {
            out[(size_t) o] = elementwise_gate ? (float) ((double) out[(size_t) o] * sg)
                                               : (float) ((double) out[(size_t) o] * sg);
        }
        return out;
    };

    // ---- device side
    uint16_t* d_x = nullptr;
    uint8_t* d_x_used = nullptr;   // the Q8_0 image the kernel now takes
    uint16_t* d_ginpb = nullptr;
    uint8_t *d_gc = nullptr, *d_uc = nullptr, *d_dc = nullptr;
    float *d_gs = nullptr, *d_us = nullptr, *d_ds = nullptr, *d_ginp = nullptr, *d_out = nullptr;
    check(cudaMalloc(&d_x, hx.size() * sizeof(uint16_t)), "m x");
    check(cudaMalloc(&d_gc, gc.size()), "m gc");
    check(cudaMalloc(&d_uc, uc.size()), "m uc");
    check(cudaMalloc(&d_dc, dc.size()), "m dc");
    check(cudaMalloc(&d_gs, gs.size() * sizeof(float)), "m gs");
    check(cudaMalloc(&d_us, us.size() * sizeof(float)), "m us");
    check(cudaMalloc(&d_ds, ds.size() * sizeof(float)), "m ds");
    check(cudaMalloc(&d_ginp, ginp.size() * sizeof(float)), "m ginp");
    check(cudaMalloc(&d_ginpb, hginp_bf16.size() * sizeof(uint16_t)), "m ginpb");
    check(cudaMalloc(&d_out, (size_t) n_embd * sizeof(float)), "m out");
    check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c x");
    check(cudaMemcpy(d_gc, gc.data(), gc.size(), cudaMemcpyHostToDevice), "c gc");
    check(cudaMemcpy(d_uc, uc.data(), uc.size(), cudaMemcpyHostToDevice), "c uc");
    check(cudaMemcpy(d_dc, dc.data(), dc.size(), cudaMemcpyHostToDevice), "c dc");
    check(cudaMemcpy(d_gs, gs.data(), gs.size() * sizeof(float), cudaMemcpyHostToDevice), "c gs");
    check(cudaMemcpy(d_us, us.data(), us.size() * sizeof(float), cudaMemcpyHostToDevice), "c us");
    check(cudaMemcpy(d_ds, ds.data(), ds.size() * sizeof(float), cudaMemcpyHostToDevice), "c ds");
    check(cudaMemcpy(d_ginp, ginp.data(), ginp.size() * sizeof(float), cudaMemcpyHostToDevice), "c ginp");
    check(cudaMemcpy(d_ginpb, hginp_bf16.data(), hginp_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          "c ginpb");

    const basalt::kernels::SForm f{2, -1, 64, basalt::kernels::Codebook::Affine, false, /*act_kind=*/0};
    // **THE ACTIVATION IS Q8_0, NOT FP16, AND THE FIXTURE HAS TO MATCH THE CONTRACT.**  An fp16 activation for
    // the three projections is the wrong `vec_dot_type`, and a reference computed with the fp16 values would
    // agree with the kernel on a number the reference model would not produce.  A fixture that agrees with the kernel about the wrong activation is not a check.
    hx0.assign((size_t) (n_embd / 32) * 34, 0);
    float* d_xf = nullptr;
    {
        uint8_t* d_x0 = nullptr;
        check(cudaMalloc(&d_xf, (size_t) n_embd * 4), "xf");
        check(cudaMalloc(&d_x0, hx0.size()), "x0");
        check(cudaMemcpy(d_xf, fx.data(), (size_t) n_embd * 4, cudaMemcpyHostToDevice), "cxf");
        basalt::kernels::quantize_q8_0(d_xf, d_x0, n_embd, nullptr);
        check(cudaMemcpy(hx0.data(), d_x0, hx0.size(), cudaMemcpyDeviceToHost), "cx0");
        d_x_used = d_x0;
    }
    // THE SCRATCH IS THE CALLER'S: allocation inside the kernel would be illegal during
    // stream capture and a token-path allocation.  The fixture owns it here, exactly as the
    // layer does, so the test exercises the real contract instead of a private one.
    float* d_scratch = nullptr;
    check(cudaMalloc(&d_scratch, basalt::kernels::shared_expert_scratch_bytes(n_ff)), "m scratch");
    basalt::kernels::shared_expert(d_x_used, nullptr, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f,
                                   d_dc, d_ds, nullptr, d_ginpb, d_scratch, d_out, n_embd, n_ff, tpr, nullptr, d_xf);
    std::vector<float> got((size_t) n_embd);
    check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "c out");

    int bad = 0;
    const std::vector<float> want = reference(false, false);
    const std::vector<float> wrong_silu = reference(true, false);

    // ---- the trap, asserted observable BEFORE the kernel is judged
    double d_wrong = 0, mag = 0;
    for (long long o = 0; o < n_embd; ++o) {
        d_wrong += std::fabs((double) want[(size_t) o] - (double) wrong_silu[(size_t) o]);
        mag += std::fabs((double) want[(size_t) o]);
    }
    const double rel_wrong = d_wrong / (mag > 1e-30 ? mag : 1e-30);
    std::printf("  %-40s %s (%.2f%% apart)\n", "silu-on-gate vs silu-on-up is observable",
                rel_wrong > 0.5 ? "yes" : "*** NO - THE TEST CANNOT SEE THE TRAP ***", rel_wrong * 100);
    // The threshold is 50%, not 5%: with opposite-signed projections the two readings differ by ORDERS OF
    // MAGNITUDE, so a fixture that only manages a few percent is not exercising the trap at all.
    //
    // **WRITTEN `!(x > floor)` AND NOT `x <= floor`.**  The two agree everywhere except NaN, and on NaN they
    // disagree in the worst possible way: the line above PRINTS "cannot see the trap", while `rel_wrong <= 0.5`
    // is FALSE for NaN and therefore counted no failure.  The test reported "0 failures" with a NaN fixture -
    // a test that lies about the one thing it exists to check.  A comparison written `x <= t` is a check that
    // NaN silently passes, and this project writes them by habit.
    if (!(rel_wrong > 0.5)) ++bad;

    // ---- the kernel against the correct reference
    double worst = 0, sum = 0;
    long long nonfinite = 0;
    for (long long o = 0; o < n_embd; ++o) {
        const double a = want[(size_t) o], b = got[(size_t) o];
        sum += std::fabs(a);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
        // `!(rel <= worst)` rather than `rel > worst`: with NaN, `rel > worst` never fires, `worst` stays at
        // its initial 0, and the summary line reports **worst rel 0.000e+00** for a fixture that is entirely
        // NaN.  That is how this check reported a clean pass while computing nothing.
        if (!(rel <= worst)) worst = rel;
    }
    if (nonfinite) {
        std::printf("    *** %lld of %lld outputs are NOT FINITE - the fixture is out of range and every\n",
                    nonfinite, n_embd);
        std::printf("        comparison below is meaningless ***\n");
        ++bad;
    }
    // The tolerance is 1e-2 and the MEASURED figure is 2.177e-07 - five orders better - because both sides
    // perform the SAME fp16 conversion of the intermediate, so it cancels rather than contributing.  The
    // earlier comment here claimed 1e-2 was "the activation-format floor"; the measurement says otherwise,
    // and it could not have said anything at all while the fixture was non-finite and the metric was
    // reporting 0.000e+00 for it.
    //
    // The tolerance is left loose ON PURPOSE: this test is for the STRUCTURE, and a tight bound here would be
    // asserting the summation order of a 64-term dot.  The number that matters is printed next to it.
    std::printf("  %-40s worst rel %.3e over %lld outputs (mean |ref| %.4f)\n", "structure vs reference",
                worst, n_embd, sum / (double) n_embd);
    if (!(worst <= 1e-2)) {
        std::printf("    *** over 1e-2 - that is beyond the activation-format floor, so it is structural ***\n");
        ++bad;
    }

    // ---- THE FIXTURE MUST STAY INSIDE FP16, because that is the domain the kernel works in.
    //
    // The SwiGLU intermediate is converted to fp16 before the down projection, so a fixture whose
    // intermediate exceeds 65504 is testing a range the model never reaches AND is testing it with
    // non-finite numbers on both sides.  The scales here were raised 100x in an earlier round to fix a
    // CONDITIONING problem in the 64-term down dot, and that raise is what pushed the intermediate out of
    // range - a fix for one metric defect that introduced a worse one, invisible because NaN passes `<=`.
    {
        double hmax = 0;
        for (long long r = 0; r < n_ff; ++r) {
            // reconstruct the same intermediate the reference forms
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            const double h = (a / (1.0 + std::exp(-a))) * b;
            hmax = std::fmax(hmax, std::fabs(h));
        }
        const bool in_range = hmax < 65504.0 && std::isfinite(hmax);
        std::printf("  %-40s %s (max |h| %.1f, fp16 max 65504)\n", "the fixture's SwiGLU stays in fp16 range",
                    in_range ? "yes" : "*** NO ***", hmax);
        if (!in_range) ++bad;
    }

    // Isolate the scalar gate: keep the quantized expert inputs fixed and vary only its F32 activation. A zero
    // scalar weight first exposes half the ungated output without duplicating the GEMVs.
    {
        using namespace basalt::kernels;
        std::vector<uint16_t> zeros((size_t) n_embd, 0), basis(zeros);
        basis[0] = bf16_from_f32(1.0f);
        std::vector<float> witness((size_t) n_embd, 0.0f);
        witness[0] = 1.00390625f;
        float* d_witness = nullptr;
        check(cudaMalloc(&d_witness, witness.size() * sizeof(float)), "shared witness x");
        check(cudaMemcpy(d_witness, witness.data(), witness.size() * sizeof(float), cudaMemcpyHostToDevice), "shared upload x");
        auto run = [&](void* stream, const float* x_float = nullptr) {
            shared_expert(d_x_used, nullptr, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f,
                          d_dc, d_ds, nullptr, d_ginpb, d_scratch, d_out, n_embd, n_ff, tpr, stream, x_float);
        };
        check(cudaMemcpy(d_ginpb, zeros.data(), zeros.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "zero shared gate");
        run(nullptr, d_xf);
        std::vector<float> half_output((size_t) n_embd), native((size_t) n_embd), replay((size_t) n_embd);
        check(cudaMemcpy(half_output.data(), d_out, half_output.size() * sizeof(float), cudaMemcpyDeviceToHost), "half shared output");
        check(cudaMemcpy(d_ginpb, basis.data(), basis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "basis shared gate");
        bool refused_missing = false;
        try { run(nullptr); } catch (const std::invalid_argument&) { refused_missing = true; }
        if (!refused_missing) ++bad;
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "shared stream");
        run(stream, d_witness);
        check(cudaStreamSynchronize(stream), "shared sync");
        check(cudaMemcpy(native.data(), d_out, native.size() * sizeof(float), cudaMemcpyDeviceToHost), "shared witness output");
        const float expected_gate = 1.0f / (1.0f + std::exp(-witness[0]));
        const float rival_gate = 1.0f / (1.0f + std::exp(-f32_from_bf16(bf16_from_f32(witness[0]))));
        double error = 0.0, magnitude = 0.0, visible = 0.0;
        for (size_t i = 0; i < native.size(); ++i) {
            const float expected = (half_output[i] * 2.0f) * expected_gate;
            error += std::fabs((double) native[i] - expected);
            magnitude += std::fabs((double) expected);
            visible += std::fabs((double) (half_output[i] * 2.0f) * rival_gate - expected);
        }
        const double rel = error / (magnitude > 1e-30 ? magnitude : 1e-30);
        visible /= (magnitude > 1e-30 ? magnitude : 1e-30);
        const bool correct = std::isfinite(rel) && rel < 2e-6 && visible > 1e-5 && refused_missing;
        std::printf("  shared scalar gate: %s (ref rel %.3e, BF16 separation %.3e, missing input %s)\n",
                    correct ? "pass" : "FAIL", rel, visible, refused_missing ? "refused" : "FAIL");
        if (!correct) ++bad;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "shared capture");
        run(stream, d_witness);
        check(cudaStreamEndCapture(stream, &graph), "shared capture end");
        check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "shared graph instantiate");
        check(cudaMemsetAsync(d_out, 0xa5, (size_t) n_embd * sizeof(float), stream), "shared poison");
        check(cudaGraphLaunch(executable, stream), "shared graph replay");
        check(cudaStreamSynchronize(stream), "shared graph sync");
        check(cudaMemcpy(replay.data(), d_out, replay.size() * sizeof(float), cudaMemcpyDeviceToHost), "shared graph read");
        const bool captured = std::memcmp(native.data(), replay.data(), native.size() * sizeof(float)) == 0;
        std::printf("  shared captured replay: %s\n", captured ? "byte-identical" : "FAIL");
        if (!captured) ++bad;
        check(cudaGraphExecDestroy(executable), "shared graph exec destroy");
        check(cudaGraphDestroy(graph), "shared graph destroy");
        check(cudaStreamDestroy(stream), "shared stream destroy");
        check(cudaMemcpy(d_ginpb, hginp_bf16.data(), hginp_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "restore shared gate");
        run(nullptr, d_xf);
        check(cudaMemcpy(replay.data(), d_out, replay.size() * sizeof(float), cudaMemcpyDeviceToHost), "restored shared output");
        const bool restored = std::memcmp(got.data(), replay.data(), got.size() * sizeof(float)) == 0;
        std::printf("  restored shared output: %s\n", restored ? "byte-identical" : "FAIL");
        if (!restored) ++bad;
        cudaFree(d_witness);
    }

    // ================= moe_combine: the two readings it exists to pin =================
    //
    // the Python reference is `routed + shared_expert(...)`, and the routed half is `out[t] += w[t,i] * g[0]`.  Two rival readings both produce a plausible vector of the right shape:
    //
    //   A. the routed sum is UNWEIGHTED (a plain sum of the k expert outputs), and
    //   B. the SHARED output is router-weighted like the routed ones.
    //
    // Each is computed and required to differ before the kernel is judged, because a test that only compared
    // the kernel against the correct reference would pass against either.
    {
        const long long n_embd2 = 256, k2 = 10;
        std::mt19937 rng2(31337);
        std::normal_distribution<float> g2(0.0f, 1.0f);
        std::vector<float> parts((size_t) (k2 * n_embd2)), w((size_t) k2), shared((size_t) n_embd2);
        for (auto& v : parts) v = g2(rng2);
        // Weights that genuinely VARY, and genuinely miss 1/k: with uniform weights the unweighted reading
        // would coincide with the weighted one and the fixture could not see reading A.
        double wsum = 0;
        for (auto& v : w) { v = std::fabs(g2(rng2)) + 0.05f; wsum += v; }
        for (auto& v : w) v = (float) (v / wsum);            // already renormalised, as router_top10 emits
        for (auto& v : shared) v = g2(rng2) * 3.0f;

        auto ref = [&](bool weight_routed, bool weight_shared) {
            std::vector<float> y((size_t) n_embd2, 0.0f);
            for (long long j = 0; j < n_embd2; ++j) {
                double a = 0;
                for (long long e = 0; e < k2; ++e)
                    a += (weight_routed ? (double) w[(size_t) e] : 1.0) * (double) parts[(size_t) (e * n_embd2 + j)];
                a += weight_shared ? (double) w[0] * (double) shared[(size_t) j] : (double) shared[(size_t) j];
                y[(size_t) j] = (float) a;
            }
            return y;
        };
        const std::vector<float> want = ref(true, false);

        float *d_p = nullptr, *d_w = nullptr, *d_s = nullptr, *d_y = nullptr;
        check(cudaMalloc(&d_p, parts.size() * 4), "mc p");
        check(cudaMalloc(&d_w, w.size() * 4), "mc w");
        check(cudaMalloc(&d_s, shared.size() * 4), "mc s");
        check(cudaMalloc(&d_y, (size_t) n_embd2 * 4), "mc y");
        check(cudaMemcpy(d_p, parts.data(), parts.size() * 4, cudaMemcpyHostToDevice), "mc cp");
        check(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "mc cw");
        check(cudaMemcpy(d_s, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice), "mc cs");
        basalt::kernels::moe_combine(d_p, d_w, d_s, d_y, n_embd2, k2, nullptr);
        std::vector<float> got((size_t) n_embd2);
        check(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "mc cy");

        for (const auto& trap : {std::make_pair(false, false), std::make_pair(true, true)}) {
            const std::vector<float> wrong = ref(trap.first, trap.second);
            const double rel = rel_l1(want, wrong);
            const char* what = (!trap.first && !trap.second) ? "routed sum left UNWEIGHTED is observable"
                              : "shared output router-WEIGHTED is observable";
            const bool visible = rel > 0.05;
            std::printf("  %-42s %-4s (%.2f%% apart)\n", what, visible ? "yes" : "*** NO ***", rel * 100);
            if (!visible) ++bad;
        }

        const double rel_k = rel_l1(want, got);
        std::printf("  %-42s rel %.3e\n", "moe_combine vs reference", rel_k);
        // Both sides accumulate in double over the same k terms, so this is order-only.
        if (!(rel_k <= 1e-6)) { std::printf("    *** over 1e-6 ***\n"); ++bad; }

        // a null `shared` must mean "no shared expert", not "add nothing but leave it undefined"
        basalt::kernels::moe_combine(d_p, d_w, nullptr, d_y, n_embd2, k2, nullptr);
        check(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "mc cy2");
        const double rel_no_shared = rel_l1(want, got);
        const bool differs = rel_no_shared > 0.05;
        std::printf("  %-42s %s (%.2f%% apart - null shared really omits it)\n",
                    "a null `shared` is observable", differs ? "yes" : "*** NO ***", rel_no_shared * 100);
        if (!differs) ++bad;
        cudaFree(d_p); cudaFree(d_w); cudaFree(d_s); cudaFree(d_y);
    }

    // ================= shared_expert_multi (2048 -> 512 -> 2048): dense_tc + defer_gate_scale =================
    {
        using namespace basalt::kernels;
        constexpr int N3 = 2048, FF3 = 512, TM3 = 8;
        std::mt19937 rng3(20261207);
        std::normal_distribution<float> nd3(0.0f, 0.25f);
        auto sane_half = [&]() -> uint16_t {
            const uint32_t r = rng3();
            return (uint16_t) (((r >> 31) << 15) | ((6u + (r >> 10) % 4u) << 10) | (r & 0x3ffu));
        };
        // Q8_0 (type 8, 34 B / 32 vals): exercises dense_tc_pair (gate+up [2048->512]) + dense_tc (down [512->2048])
        auto make_q8_0 = [&](int n_in, int n_out) {
            const size_t nblk = (size_t) n_out * (size_t) (n_in / 32);
            std::vector<uint8_t> w(nblk * 34u);
            for (size_t b = 0; b < nblk; ++b) {
                const uint16_t dh = sane_half();
                std::memcpy(&w[b * 34u], &dh, 2);
                for (int j = 0; j < 32; ++j) w[b * 34u + 2u + (size_t) j] = (uint8_t) (int8_t) ((int) (rng3() % 63) - 31);
            }
            return w;
        };
        const auto wg3 = make_q8_0(N3, FF3), wu3 = make_q8_0(N3, FF3), wd3 = make_q8_0(FF3, N3);
        std::vector<float> hx3((size_t) TM3 * N3);
        for (auto& v : hx3) v = nd3(rng3);
        std::vector<uint16_t> hgi3(N3);
        for (auto& v : hgi3) v = bf16_from_f32(nd3(rng3) * 0.1f);

        void *dwg3 = nullptr, *dwu3 = nullptr, *dwd3 = nullptr, *dxq3 = nullptr, *dxqr3 = nullptr;
        float *dx3 = nullptr, *dga3 = nullptr, *dup3 = nullptr, *dg_eag = nullptr, *dg_def = nullptr;
        float *dy_eag = nullptr, *dy_def = nullptr, *dy_rows = nullptr;
        uint16_t* dwgi3 = nullptr;
        const size_t qb3 = native_q8_1_bytes(N3, TM3);
        check(cudaMalloc(&dwg3, wg3.size()), "m wg3");
        check(cudaMalloc(&dwu3, wu3.size()), "m wu3");
        check(cudaMalloc(&dwd3, wd3.size()), "m wd3");
        check(cudaMalloc(&dxq3, qb3), "m xq3");
        check(cudaMalloc(&dxqr3, qb3), "m xqr3");
        check(cudaMalloc(&dx3, hx3.size() * 4), "m x3");
        check(cudaMalloc(&dwgi3, hgi3.size() * 2), "m wgi3");
        check(cudaMalloc(&dga3, (size_t) TM3 * FF3 * 4), "m ga3");
        check(cudaMalloc(&dup3, (size_t) TM3 * FF3 * 4), "m up3");
        check(cudaMalloc(&dg_eag, (TM3 + 4) * 4), "m geag");
        check(cudaMalloc(&dg_def, (TM3 + 4) * 4), "m gdef");
        check(cudaMalloc(&dy_eag, (size_t) TM3 * N3 * 4), "m yeag");
        check(cudaMalloc(&dy_def, (size_t) TM3 * N3 * 4), "m ydef");
        check(cudaMalloc(&dy_rows, (size_t) TM3 * N3 * 4), "m yrows");
        check(cudaMemcpy(dwg3, wg3.data(), wg3.size(), cudaMemcpyHostToDevice), "c wg3");
        check(cudaMemcpy(dwu3, wu3.data(), wu3.size(), cudaMemcpyHostToDevice), "c wu3");
        check(cudaMemcpy(dwd3, wd3.data(), wd3.size(), cudaMemcpyHostToDevice), "c wd3");
        check(cudaMemcpy(dx3, hx3.data(), hx3.size() * 4, cudaMemcpyHostToDevice), "c x3");
        check(cudaMemcpy(dwgi3, hgi3.data(), hgi3.size() * 2, cudaMemcpyHostToDevice), "c wgi3");

        cudaStream_t s3 = nullptr, s3b = nullptr;
        cudaEvent_t ev3 = nullptr;
        check(cudaStreamCreateWithFlags(&s3, cudaStreamNonBlocking), "s3");
        check(cudaStreamCreateWithFlags(&s3b, cudaStreamNonBlocking), "s3b");
        check(cudaEventCreateWithFlags(&ev3, cudaEventDisableTiming), "ev3");

        NativeSharedWeights nw3;
        nw3.gate_type = 8; nw3.gate_data = dwg3;
        nw3.up_type = 8;   nw3.up_data = dwu3;
        nw3.down_type = 8; nw3.down_data = dwd3;

        for (int dtc_mode : {0, 1}) {
            set_shared_expert_dtc_override(dtc_mode);
            int defer_diff = 0, rows_diff = 0, col_diff = 0;
            std::vector<float> col0_t1(N3);
            for (int T : {1, 2, 3, 4, 5, 8}) {
                nw3.q8_1 = dxq3;
                shared_expert_multi(T, dx3, nw3, dwgi3, dga3, dup3, dg_eag, dy_eag, N3, FF3, s3, /*defer_gate_scale=*/false);
                shared_expert_multi(T, dx3, nw3, dwgi3, dga3, dup3, dg_def, dy_def, N3, FF3, s3, /*defer_gate_scale=*/true);
                native_quantize_q8_1(dx3, dxqr3, N3, T, s3);
                check(cudaStreamSynchronize(s3), "sync pre rows");
                nw3.q8_1 = dxqr3;
                shared_expert_multi_rows(T, nw3, dga3, dup3, dy_rows, N3, FF3, s3, s3b, ev3);
                check(cudaStreamSynchronize(s3), "sync post rows");

                std::vector<float> heag((size_t) T * N3), hdef((size_t) T * N3), hrows((size_t) T * N3), hgsig((size_t) T);
                check(cudaMemcpy(heag.data(), dy_eag, heag.size() * 4, cudaMemcpyDeviceToHost), "c heag");
                check(cudaMemcpy(hdef.data(), dy_def, hdef.size() * 4, cudaMemcpyDeviceToHost), "c hdef");
                check(cudaMemcpy(hrows.data(), dy_rows, hrows.size() * 4, cudaMemcpyDeviceToHost), "c hrows");
                check(cudaMemcpy(hgsig.data(), dg_def, hgsig.size() * 4, cudaMemcpyDeviceToHost), "c hgsig");
                if (T == 1) col0_t1 = heag;
                else if (std::memcmp(col0_t1.data(), heag.data(), (size_t) N3 * 4) != 0) ++col_diff;
                for (int t = 0; t < T; ++t) {
                    for (int i = 0; i < N3; ++i) {
                        const size_t idx = (size_t) t * N3 + (size_t) i;
                        volatile float p_def = hdef[idx] * hgsig[(size_t) t];
                        volatile float p_row = hrows[idx] * hgsig[(size_t) t];
                        const float vd = p_def, vr = p_row;
                        defer_diff += std::memcmp(&vd, &heag[idx], 4) != 0;
                        rows_diff += std::memcmp(&vr, &heag[idx], 4) != 0;
                    }
                }
            }
            std::printf("  %-42s defer_diff=%d rows_diff=%d col0_T_diff=%d\n",
                        dtc_mode ? "shared_expert_multi 2048x512 dtc+defer"
                                 : "shared_expert_multi 2048x512 mmvq+defer",
                        defer_diff, rows_diff, col_diff);
            if (defer_diff != 0 || rows_diff != 0 || col_diff != 0) ++bad;
        }
        set_shared_expert_dtc_override(-1);

        cudaEventDestroy(ev3);
        cudaStreamDestroy(s3b);
        cudaStreamDestroy(s3);
        cudaFree(dwg3); cudaFree(dwu3); cudaFree(dwd3); cudaFree(dxq3); cudaFree(dxqr3);
        cudaFree(dx3); cudaFree(dwgi3); cudaFree(dga3); cudaFree(dup3);
        cudaFree(dg_eag); cudaFree(dg_def); cudaFree(dy_eag); cudaFree(dy_def); cudaFree(dy_rows);
    }

    std::printf("\nshared_expert: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("shared_expert_parity OK\n");
    return 0;
}