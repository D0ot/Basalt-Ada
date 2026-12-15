# `qwen4exp` (`Qwen4-35B-A3B` · `sm_89` 2×TC) 模块级不变量与算子红线

本目录承载 `Qwen4-35B-A3B`（`n_embd=2048, n_ff=512, n_layers=40` [30 GDN + 10 QSA], `NE=256, top-8 + 1 shared`, `G=8, HD=256, IQ=4`, 原生 `1M` RoPE）在 **已启用 `gpu_unlock`（双倍 `BF16/FP16/TF32 -> FP32` Tensor Core）的 RTX 4070 12 GB（`sm_89`, 46 SMs, 36 MiB L2）** 上的全部核心路径。修改本目录或关联 CUDA 算子时必须死守以下 **7 条硬不变量**：

## 1. `sm_89` 严格 `0 B` 栈帧与 `128 KiB` L1/smem 物理边界
- **`0 B` 栈帧契约**：所有新增或修改的 `qwen4exp` 内核经 `cuobjdump -res-usage` 检查必须满足 **`STACK: 0`**（全二进制单卡上限 `<= 288 B`）。
  - **禁止**在设备端对 `__global__` 传入的 `c[0x0]` 常量内存结构体做**运行期变量下标寻址**或**绑定局部结构体引用**（曾导致 `PointArgs` `128 B`、`PairMat` `48 B` 局部栈物化）；必须用 `#pragma unroll` 编译期常量索引或三元标量字段选择。
  - **线程上限**：`sm_89` 单 SM 最大驻留 `1,536` 线程，禁止对 `sm_89` 标注超过 `1536` 的 `__launch_bounds__(256, 8)`（用 `#if BASALT_CUDA_CC >= 90` 隔离）。
- **L1 与 I-cache 悬崖**：`sm_89` 每 SM 共享内存与 L1 合计 `128 KiB`。在 `T=9..16` 双槽宽窗下，单次 2048 维激活达 `36–128 KiB`：
  - 稠密与投影热核动态 `smem` 须压在 `12–24 KiB`（如 `dense_tc` 走三阶段 `launch_s`、`bf16_mmvf_multi_nr` 用 `NR=2/4` 跨行复用激活），严禁申请 `>= 45 KiB × 2 CTA` 饿死 L1。
  - 宽窗核禁止无节制完全展开（单核 SASS 控制在数千行内，防止 `150+ KiB` 指令体击穿 L0/L1 I-cache）。

## 2. `gpu_unlock` 双倍 FP32-acc MMA 与硬件参数推导
- **算力假设**：Prefill（`block_scores_bf16_kernel`、NVFP4 `prompt_attn_warp_kernel`、`thin_kernel`）及 `dense_tc` 均依赖 `gpu_unlock` 下的 2× `m16n8k16` FP32 累加吞吐（可用 `basalt-device --require-2x-tc` 校验）；解码侧 `BASALT_BF16_MMA` 与 `BASALT_QSA_DEC_TC` 提供解锁态 Tensor Core 加速，默认保持 `0` 仅用于旧 CUDA-core FP32 路径逐位回归比对。
- **禁止硬编码单卡 L2 魔数**：QSA 预填充打分窗口通过按设备序号原子缓存的 `cudaDevAttrL2CacheSize` 按 `2/3 L2` 动态推导（36 MiB L2 上为 `24 MiB`，见 `prefill/qsa_select_plan.hpp` 与 `prefill/qsa.cpp`）。

## 3. 五层量化快路径白名单对称性（面向 Qwen4 多量化变体）
新增或适配任何 `Qwen4-35B-A3B` 量化格式（Unsloth `UD-*`、ISTA `GSQ-RCO` 异构混合或新 `IQ*/K-quant`）时，必须同步核查 5 处白名单并运行 `python3 tools/audit_pack_fastpaths.py <pack> [--ple-model <ngram.gguf>] --strict`：
1. **MoE Decode**：`kernels/dec_moe.cuh` 中的 `DM_PAIRS(TG, TD)` 与异构 `Gate != Up` 的 `DM_MIX(TG, TU, TD)`（漏配会静默跌出 40 层 `dec_moe_glue`）。
2. **MoE Prefill**：`prefill/moe_fused_iq.cu` 的 `v2_gu_covered` / `v2_d_covered`（Gate/Up 与 Down 按 `OR` 独立准入 `v2_kernel`，依赖 `n_ff=512 % 256 == 0` 或 `Q2_0`/`IQ4_NL`）、`native_kernel`（含 `FUSED_MIX` `(IQ2_S, IQ2_XXS)`）与 `MMQ point_group` 回退。
3. **稠密投影、共享专家与 Indexer**：`attn_*`/`ssm_out` 覆盖 `kernels/dense_tc.cu` 的 9 种量化格式（要求 4B 对齐）或常驻 `BF16`；在 `sm_89` 默认配置下 `shared_expert_dtc_enabled() == false`（`kernels/shared_expert.cu:98-114`，为避让主流 `dec_moe_glue` 动态 `smem` 而全量走高优侧流 `sh_hi_` 的 `native_mmvq`，仅显式 `BASALT_SH_DTC=1` 时前 9 种切 `dense_tc`），故 `ffn_{gate,up,down}_shexp.weight` 支持 `native_mmvq_supported` **全部 17 种量化格式**（含真实包 `ffn_down_shexp` 常用的 `Q4_0`/`Q5_0`，见 `decode/layer.cpp:376`；**严禁 `BF16` 或 `Q2_K`**）；`indexer.{q,k}_proj.weight` **必须保持 `BF16`**（`decode/layer.cpp:1028`）。
4. **词表验证头**：`NativeHead` 仅支持 `native_mmvq_supported` 的 17 种量化格式（**`output.weight` 不支持 `BF16`**）；其中 `Q6_K`（`q6k_vhead` / `q6k_head_mmvq`）为**单拍 `1..16` 列**快路径，`Q8_0`（`q80p_vhead` 位平面）与 `Q5_K`（`q5k_head_mmvq`）为**双拍 `2×8` 列**专用核。
5. **外部共享 PLE**：`kernels/ngram.cpp`（`PleTable::open`）支持 `Q8_0`、`Q5_1`、`Q5_0`、`IQ4_NL`、`BF16` 共 5 种格式；注意 `--ple-row-cache 4194304` 是按共享 `Q8_0`（`136 B/row ≈ 544 MiB`）定容的。

## 4. 双轨 `block_q8_1` 精度边界（FTZ vs 0-ULP IEEE-754）
- **Half-0（GDN/QSA 读）与 `output_hc`**：使用内联 FTZ PTX `q8_1`（`xq_ieee = false`）。
- **Half-1（FFN/MoE 读，写入 `v_.nat_xq_`）**：**必须强制 `xq_ieee = true`（0-ULP IEEE-754）** 以逐位对齐 `quantize_q8_1_rows` / `dm_route_kernel`，且严禁与高优侧流 `sh_stream` 上 `shared_expert_multi` 独占的 `v_.sh_xq_` 混用缓冲区。

## 5. 单流 `+0 B` 显存隔离与 `T = 1..16` 列位置逐位不变性
- **单流零增量**：`o.batch <= 1` 必须锁死 `kVerifyMaxT = 8`、`QfnDflash2` `n_stores = 1`、`q6k_vhead` `33,024 B` 固定前缀，绝不因双槽特性减少单流 `512K/1M` 任一热专家槽。
- **列位置逐位不变性**：所有 `1..16` 行/列算子的核派发与归约顺序**只能取决于矩阵静态形状 `(TYPE, n_in, n_out)`，绝不能随本次动态列数 `ncols` 或列下标改变**；改动后必跑 `tools/batch_identity.py --slots 2`（`temp=0` 下 `batch=1 == batch=2 alone == batch=2 together`）。

## 6. `active_geometry()` 与五流 CUDA Graph 时序禁区
- **显式几何初始化**：`basalt::core::active_geometry()` 未显式设置时零副作用返回 122B 缺省几何 `2560×640`（供 `cvec_parity`、`s2_expert_grouped_parity`、`mid_chain_parity`、`prefill_fused_moe_test`、`prefill_fused_iq_test` 等 5 个 `2560×640` 合成单测直接依赖）；凡测试 **`Qwen4-35B-A3B`（`2048×512`）或任何非 `2560×640` 几何**的独立二进制，必须在入口显式调用 `set_active_geometry(...)`（`ModelGeometry`、`active_geometry()`、`set_active_geometry()` 与 `has_active_geometry()` 均位于 `model_qwen4exp_kernels` 的 `kernels/geometry.{hpp,cpp}` 并由 `decode/layout.hpp` 重导出，无需为此反向链接 `model_qwen4exp_engine`；自检示例见 `tests/core/layout_check_test.cpp`）。
- **五流禁区**：① `loan_return_.state.active()` 期间禁启 `adapt_fast`；② `ov_active` 重叠预填充期间禁止 `draft_stream_` 触发新 Graph 捕获（依赖启动期 `1..16` 图预热）；③ `/v1/trim` 落盘前必须串行完成 `ver.wait_commit()`、`finish_loan_return()` 与 `ConversationStore` 同步刷盘。

## 7. `.bcs` 会话快照指纹与 `basalt::platform::env` 统一环境变量契约
- **快照指纹完整性（`serve/conversation.cpp`）**：凡是影响 KV 缓存物理排布、量化偏置（如 `nvfp4_rot`、`nvfp4_vbias`）、QSA 索引格式（`qsa_idx fp8`）、RoPE 参数或主干/`--ple-model` 权重的改动，**必须同步编码进 `conversation_identity()`**，防止旧 `.bcs` 快照被跨配置误加载。
- **禁止裸 `std::getenv`**：所有 `BASALT_*` 运行时诊断与消融开关必须通过 `basalt::platform::env`（`EnvLatch` / `PerDeviceEnvLatch` 及 `serve/engine/env.py`）统一解析锁存并补齐 `tests/platform/env_test.cpp` 单测。

## 8. 子模块必跑 Parity 速查
- 超连接 / 稠密 / 词表头：`hc8_parity --bench`、`hc_fused_parity`、`gr_parity --selftest`、`dense_tc_parity`、`bf16_gemv_parity`、`q6k_vhead_parity`、`q80_vhead_parity`、`q5k_head_parity`、`cvec_parity`
- QSA / 流式 KV / RoPE：`qsa_scores_parity 20`、`qsa_topk_parity`、`qsa_prompt_attn_parity`、`qsa_dec_attn_parity`、`qsa_seg_parity`、`kv_stream_parity`、`nvfp4_idx_fp8_host_test`、`rope_parity`
- MoE / 路由 / 投机草稿 / 布局：`layout_check_test`、`route_window_parity`、`shared_expert_parity`、`s2_expert_grouped_parity`、`dec_moe_parity`、`prefill_fused_iq_test`、`dual_dflash2_plan_test`、`v20_fix1_host_test`
