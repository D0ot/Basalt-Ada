# Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp`)

Both **Qwen4-35B-A3B** (`HV=32`, `top_k=8`, 160M-row PLE/Engram, 1M native context) and **Qwen3.8-Flash-Next** (`HV=48`, `top_k=10`, 256K native context) share the `qwen4exp` adapter and run with `basalt serve PACK`. What they support next to the others: [models](index.md). Rounding and quality: [precision](../precision/qwen38-flash-next.md).

## Pack

Packs on [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt), all named `Qwen3.8-FN-` plus:

- `NVFP4-DQ6_K` (default) and `NVFP4-DQ8`: NVIDIA's NVFP4 experts. `D` is the dense projections' format: Q6_K, or Q8_0 for DQ8.
  DQ8 is slower than DQ6_K and has a lower KLD ([precision](../precision/qwen38-flash-next.md#6-bit-dense-projections)).
- `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XS`, `UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL` and `Q8_0`: Unsloth's GGUF types.
- Unsloth's `UD-IQ1_S` GGUF converts as shipped (70.4 GB). One of its layers has IQ2_S gate and IQ2_XXS up rows; every layer runs
  the same fast kernels as the other UD packs.

Sizes are on the card. The layout, and how to build a pack: [model file](../model-file.md).

## Memory

- **Context & KV:** `--max-context`, default 8,192. `--kv fp16` (default), `int8` (1,056 B/cell), `k8v4` (816 B/cell: INT8 K + rotated Q4_0 V), `nvfp4` (576 B/cell unrotated E2M1 + UE4M3 on QSA and MTP; compatible with `--kv-resident`), and `q4_0` trade precision for VRAM ([precision](../precision/qwen38-flash-next.md#measured-costs)). `--qsa-idx auto|fp8|fp32` selects QSA sparse-indexer pooled key storage (`fp8` uses 144 B/block vs 512 B/block in `fp32`; `auto` defaults to `fp32` unless `BASALT_QSA_IDX_FP8=1`).
- **PLE / Engram table:** `--ple-model FILE` reads `per_layer_token_embd.weight` from a shared `.basalt` or `.gguf` file so multiple trunk quantizations converted with `--no-ple` can share one table. `--ple-io auto` (Qwen4's default) mmaps the table in RAM when room remains above the reserve after placing experts, else falls back to `direct` 4 KiB reads with `--ple-row-cache 4194304` (`~544 MiB` for `Q8_0`).
- **Experts:** the main card's cache holds the most routed ones, system RAM the rest, and an adaptive tier moves them as the
  conversation changes ([adaptive tier](../configuration/adaptive.md)).
- **RAM:** before the RAM copy, the checkpoint blocks of every slot are allocated (page-locked, so a checkpoint saves and
  restores at link speed and a save runs beside the first decode window) and the RAM of the page-locked prompt buffers
  is held: the PLE rows at the largest chunk, a split's hand-offs, and the peer's prompt layers' weights, hand-offs and staging.
  Each buffer takes its held RAM when it is made; what none takes goes back before the top-up. The copy then leaves
  `--ram-reserve-mib` free beside the driver's page tracking (`RAM floor X GiB of N GiB free` when experts stay on the SSD).
  The start's pass fills the main card first; the copy takes its RAM as the pass reads into it and is page-locked once read.
- **Cards:** `gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)); one card is the default, and the
  start warns when `gpu` is unset and more are visible.
  - `peer` (up to four cards): the main card runs every layer; each peer holds experts the main card does not, computes their rows
    in every decode window and their share of each prompt chunk, and reads a share of the layers of long prompts. A peer faster
    than the main card also takes a share of each GDN mixer and of the head. The peer run scores BF16 KLD 0.06174 against
    0.06221 on one card, top-1 91.84% against 91.80% ([wikitext KLD](../precision/quality.md#wikitext-kld)).
  - `split` (up to eight cards): the layers are cut by `gpu-share` (free VRAM by default), each card holding its layers' dense
    weights, caches and experts; windows overlap on two cards ([GPUs](../configuration/gpus.md#split-mode)).
  - `tensor` is refused.
- **Elastic KV:** with `--max-context` above 32,768 (and not with `--kv-resident`, `--vram-elastic` or `gpu-mode split`), each session
  backs its first 32,768 cells at start. More cells come from the expert cache when a request needs them, and go back when it does
  not. An idle conversation's KV moves to RAM after 15 s. The startup line `elastic KV: ...` shows the figures, and
  `elastic KV: about N cells fit in the S sessions ...` gives the ceiling: the cells all sessions can hold before the expert
  cache reaches the slots a prompt chunk needs, past which a request is refused. `/v1/status` gives its current value as
  `context.elastic_kv_ceiling` (null without elastic KV), so a client can compact a conversation first.

## Long prompts

- `--prefill auto` reads a long prompt in the fewest equal chunks under a cap. On one card that holds every expert in VRAM the
  cap is 16,384 tokens: a longer chunk's expert-cache loan costs more to refill over PCIe than it saves. When experts stream
  from RAM, or the cards run in `gpu-mode peer` or a layer split, it is 65,536 (16,384 for experts under 1.5 MiB), since every
  chunk streams the experts again. What the expert cache can lend a chunk can lower it. The CPU computes 0.6 of the prompt
  experts that stream (`--prefill-cpu-share`).
- A fresh part of 64 tokens or fewer goes through decode windows (`--short-read`).
- With `gpu-mode peer`, a long prompt is read as a pipeline over the cards ([GPUs](../configuration/gpus.md#peer-mode)).
- Prompts beside decoding slots: [running](../running.md#prompts-beside-decoding-slots).

## Drafting

On when the pack carries a **DFlash2** (`dflash2/*`) or **MTP** (`mtp/*`) drafter. `--drafter auto|dflash2|mtp` selects the drafter (`auto` prefers `dflash2` on single-GPU runs when attached, else `mtp`). `--spec N` sets the verify window (default 8: the last accepted token plus up to 7 drafts; `--spec 0` disables drafting). With `dflash2` and `--parallel 2 --spec 8` on 8-expert packs (`Qwen4-35B-A3B`), two concurrent 8-row blocks verify together in a single 16-row pass (`16 * 8 = 128 <= kDmCap`). `--suffix-draft` (default 3) also proposes tokens from earlier context repeats. Output under greedy or exact sampling matches plain decoding ([precision](../precision/qwen38-flash-next.md#drafting-does-not-change-output)).

## Parallel slots

`--parallel N` (1 to 8) serves N requests at once ([running](../running.md#concurrent-requests---parallel-n)).

## Images and video

`--vision dynamic`, a GPU number or `cpu` ([vision](../running.md#vision---vision)). Video works with images on and FFmpeg on the
machine; frames decode on the GPU with NVDEC ([video](../running.md#video)).

## Lossy flags

Off by default. `--relaxed-drafting`, `--route-prior` and `--route-tail-skip` each change output, and each is named in one start
warning. What they do and what they cost: [precision](../precision/qwen38-flash-next.md#relaxed-drafting); the two routing flags
work the same on every MoE model ([quality](../precision/quality.md#lossy-routing-flags)).

## Diagnostic & Ablation Overrides (`sm_89`)

Latched once at process start (`basalt env: active overrides: ...` on stderr when set):
- `BASALT_DEC_MOE_GLUE=0|1` (default `1`): when Half-1 writes inline IEEE `q8_1` (`v_.nat_xq_`), fuse CUDA0 VRAM expert group planning into the gate/up launch (`dec_moe_glue`) with side-stream `mode=2` ring publication; `0` uses standalone `dec_moe_route` (`DmRouteArgs::skip_xq` reuses `v_.nat_xq_` without double quantization).
- `BASALT_HC8_FFN_Q8=0|1` (default `1`) and `BASALT_HC8_ATTN_Q8=0|1` (default `1`): inline `block_q8_1` activation quantization inside Half-1 (`can_gr1_q8` / `can_hcf1_q8` via `hc8_gr` `hc8_up_q8` or `hc_fused_a3b`) and Half-0 (`gr0_q8`).
- `BASALT_HC_FUSED=auto|0|1` and `BASALT_HC_FFN=auto|0|1`: Half-0 / Half-1 persistent `hc_fused_read` (`hc_fused` / `hc_fused_a3b`). `auto` enables on `sm_90+` or `>= 96`-SM `sm_89` GPUs (staying off on 46-SM RTX 4070 where high-occupancy `hc8_gr` runs); setting `BASALT_HC_FFN=1` enables Half-1 `hc_fused_read` independently of `BASALT_HC_FUSED`.
- `BASALT_QSA_PREFILL_FP32=auto|0|1|<blocks>`: `--qsa-idx fp32` prefill scorer depth threshold (`auto` switches from BF16 MMA to 3xTF32 at 65,536 indexer blocks / 262,144 tokens at `idx_block = 4`).
- `BASALT_QSA_DEC_TC=0|1` (default `0`) and `BASALT_BF16_MMA=0|1` (default `0`): opt-in `sm_89` FP32-accumulated Tensor Core paths for decode/verify QSA and multi-row BF16 projections (default `0` preserves bitwise IEEE FP32 references).
- `BASALT_NVFP4_VBIAS=0|1` (default `1`): `16x` exponent bias on `--kv nvfp4` V micro-block scales (`0` opts out).
- Do not pass `--profile` during throughput A/B runs: `--profile` disables side-stream forks (`sh_fork`, `pk_ring`, `dec_moe_glue`) and PDL to isolate per-stage timers.

## Limits

- **Two-card idle sleep** can drop the second card's experts until restart (seen at context 8,192 without elastic KV, not at 64K or
  262,144).
