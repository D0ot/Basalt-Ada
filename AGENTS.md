# AGENTS.md — Basalt-Ada (`sm_89` Unlocked 2×TC · `Qwen4-35B-A3B` Fork)

本仓库是 `D0ot/Basalt-Ada`（上游锚点 `KurrynDev13/Basalt-Ada@620095845f86`），专门面向 **NVIDIA Ada Lovelace `sm_89`（主力设备：RTX 4070 12 GB, 46 SMs, 36 MiB L2，已通过 `gpu_unlock` 解锁双倍 `FP16/BF16/TF32 -> FP32` Tensor Core 算力 `~89.82 TFLOPS @ 200W`）** 运行 **`Qwen4-35B-A3B`（`src/models/qwen4exp`，`2048×512`, `NE=256`, `top-8`, `G=8`）的各种量化变体**。

> **重要覆盖声明（最高优先级）**：根目录 [CONTRIBUTING.md](CONTRIBUTING.md) 保留自最初上游 `jesdga95/basalt`，其中关于 **“仅限 Blackwell (`sm_120`)”、“禁止旧架构”、“`area: what it does` 提交格式”、“禁止 rebase 整理提交栈”** 的条款在本 Fork 中**均已被覆盖**。所有本地与远程 Coding Agent 进入本仓库时，必须严格遵守本文件与外层工作区 `../AGENTS.md`（若在外层工作区内）的规约。

## 1. 构建、测试与双仓协同红线

1. **禁止直接在根目录执行 `cmake -B build` 覆盖二进制**：
   - 在双仓工作区中，始终通过外层 `../build-basalt.sh v<N> --testing` 编译到隔离目录 `build-v<N>/`（默认 `-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS="qwen4exp;inkling2"`），严禁侵入修改 `CMakeLists.txt` 的默认输出目录约定。
   - 构建完成后必须通过 `./build-v<N>/basalt-device --selftest`（内置自动 `P8 -> P0` 升频预热，验证显存 Arena 对齐与 `sm_89` 2× `BF16->FP32` MMA 解锁吞吐 `>= 1.40 TFLOPS/SM`；正式跑分门禁可加 `--require-2x-tc`）。
2. **代码边界静态检查**：
   - 任何 C++/CUDA 变更提交前必须运行以下 4 项静态架构门禁，并确保 **4/4 全部 `0` 违规通过**：
     - `tools/check_cu_includes.sh`（严禁未在 `tools/cu_includes.allow` 登记的 `.cu` 互相 `#include`）
     - `tools/check_platform_boundary.sh`（严禁在 `src/platform` 外新增裸 OS 宏或系统调用）
     - `tools/check_stderr_logging.sh`（引擎日志统一走 `basalt::log::{info,warn,error}`）
     - `tools/check_model_layering.sh`（共享层保持模型无关，`qwen4exp` 专属逻辑留在 `src/models/qwen4exp/`）
3. **语义化正交提交栈（Conventional Commits）**：
   - 提交说明统一采用标准 `feat(scope): ...`、`perf(scope): ...`、`fix(scope): ...`、`test(scope): ...`、`docs(scope): ...`。
   - 保持相对 `620095845f868e4cb618fd3e092905a35fe31ecb` 的干净线性正交提交栈，每一笔内层提交后须通过外层 `../scripts/sync-iter.py --export-patches --sync` 同步导出纯文本 `../patch/*.patch` 并通过 `--check` 校验。
   - **未经用户明确许可，严禁向任何远端执行 `git push`**。

## 2. `Qwen4-35B-A3B` × 解锁版 `sm_89` 核心不变量导引

修改 `src/models/qwen4exp/` 或 `src/kernels/cuda/` 前，**必须先阅读 [`src/models/qwen4exp/AGENTS.md`](src/models/qwen4exp/AGENTS.md)**，其中固化了：
- **`0 B` CUDA 核函数栈帧红线**（单卡总上限 `<= 288 B`、`qwen4exp` 新增/改动热核 `cuobjdump -res-usage` 严格 `STACK: 0`）；
- **`gpu_unlock` 2× FP32-acc MMA 算力假设** 与 `sm_89` `128 KiB` L1/Shared Memory 容量悬崖；
- **五层量化格式快路径白名单**（新增或验证任何 Qwen4 量化包请运行 `python3 tools/audit_pack_fastpaths.py <pack> [--ple-model <ngram.gguf>] --strict`）；
- **单流 `kVerifyMaxT = 8` `+0 B` 显存隔离** 与 **`T = 1..16` 列位置逐位不变性（Column/Width Bitwise Invariance）**；
- **统一环境变量组件 `basalt::platform::env`**（新增或读取任何 `BASALT_*` 开关必须通过 `include/basalt/platform/env.hpp` 与 `serve/engine/env.py` 锁存并纳入启动覆盖日志，严禁在业务 `.cpp/.cu` 直接调用 `std::getenv`）；
- **`.bcs` 会话快照身份哈希 `conversation_identity()` 同步规则**。
