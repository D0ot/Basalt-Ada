# AGENTS.md

Basalt-Ada is a local inference engine targeting NVIDIA Ada Lovelace (`sm_89`) alongside upstream Blackwell (`sm_120`) paths on Linux and Windows x64. A model runs on one GPU, optionally with more GPUs as peer or split tiers, and, for mixture-of-experts models, system RAM and NVMe SSD holding colder experts (a dense model runs on one GPU). The C++/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Fine-grained, complete commits.** Split commits finely by feature or fix and never bundle different features or unrelated fixes together; every commit on its own must build cleanly and leave the project complete with no broken functionality.
- **No amends, no force-pushes.** Always make new commits.
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
## Ada Lovelace (`sm_89`) 2xTC & `Qwen4-35B-A3B` Workspace Gates

- **Isolated versioned builds only.** When working inside the dual-repo workspace, build via outer `../build-basalt.sh v<N> --testing` into isolated `build-v<N>/` directories (`-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS="qwen4exp;inkling2"`) rather than running unisolated `cmake -B build` in the repository root.
- **`gpu_unlock` 2x FP32-accumulate Tensor Core verification.** Primary target hardware is unlocked NVIDIA Ada `sm_89` (`RTX 4070 12 GB`, 46 SMs, 36 MiB L2, ~89.82 TFLOPS `BF16/FP16/TF32 -> FP32` @ 200 W). Run `./build-v<N>/basalt-device --selftest` (or `--require-2x-tc` before benchmarks) to verify `>= 1.40 TFLOPS/SM` unlocked 2x MMA throughput after driver reloads.
- **Zero-violation static architecture checks.** Before committing C++/CUDA changes, run `tools/check_cu_includes.sh`, `tools/check_platform_boundary.sh`, `tools/check_stderr_logging.sh`, and `tools/check_model_layering.sh` (all four must pass with 0 violations).
- **Module-scoped `qwen4exp` kernel invariants & quantization fastpaths.** Read [src/models/qwen4exp/AGENTS.md](src/models/qwen4exp/AGENTS.md) before modifying `src/models/qwen4exp/` or `src/kernels/cuda/` (0 B hot-kernel stack frame, 128 KiB L1/smem ceiling, `T=1..16` column/width bitwise invariance, `+0 B` solo `kVerifyMaxT=8` VRAM isolation, latched `basalt::platform::env`, and 5-tier fastpath verification via `python3 tools/audit_pack_fastpaths.py <pack> --strict`).
