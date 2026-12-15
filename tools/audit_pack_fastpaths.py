#!/usr/bin/env python3
"""Audit Qwen4-35B-A3B (.basalt / .gguf) quantization fastpath coverage directly against live C++/CUDA kernel tables.

Parses all 5 authoritative C++/CUDA fastpath & loader whitelists directly from repository source files:
  1. Dense 2D projections (`dense_tc.cu` + `native_mmvq.cu` + `layer.cpp` shexp/indexer constraints)
  2. MoE Decode 40-layer glue (`DM_PAIRS` & `DM_MIX` in `src/models/qwen4exp/kernels/dec_moe.cuh`)
  3. MoE Prefill fused kernels (`setup_v2`, `setup_one`, `FUSED_MIX`, `native_v2_covers` in `moe_fused_iq.cu`)
  4. LM Head / Verify Head (`native_head.cpp` & `record_head.cpp`: 1-beat 1..16-col `Q6_K`, 2-beat 2x8-col `Q8_0`/`Q5_K`)
  5. Engram / PLE streaming table (`PleTable::open` in `src/models/qwen4exp/kernels/ngram.cpp`)

Usage:
  python3 tools/audit_pack_fastpaths.py --emit-matrix-md
  python3 tools/audit_pack_fastpaths.py /path/to/Qwen4-35B-A3B-*.basalt [--ple-model /path/to/ngram.gguf] [--strict]
"""
from __future__ import annotations

import argparse
import dataclasses
import io
import json
import pathlib
import re
import struct
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gguf_reader import GGML_TYPES, GGUF_MAGIC, GGUF_META  # noqa: E402
from model_file import ModelFile  # noqa: E402

NAME_TO_TYPE: dict[str, int] = {name: tid for tid, name in GGML_TYPES.items()}


@dataclasses.dataclass(frozen=True)
class KernelFastpathTables:
    dm_pairs: frozenset[tuple[int, int]]
    dm_mix: frozenset[tuple[int, int, int]]
    dense_tc_types: frozenset[int]
    native_mmvq_types: frozenset[int]
    prefill_v2_gu: frozenset[int]
    prefill_v2_extra_down: frozenset[int]
    prefill_v1_gu: frozenset[int]
    prefill_fused_mix: frozenset[tuple[int, int]]
    vhead_1beat_types: frozenset[int]
    vhead_2beat_spec_types: frozenset[int]
    vhead_i8p_supported: bool
    ple_supported_types: frozenset[int]


def type_name(tid: int) -> str:
    return GGML_TYPES.get(tid, f"TYPE_{tid}")


def load_kernel_tables(repo_root: pathlib.Path = REPO_ROOT) -> KernelFastpathTables:
    # 1. MoE Decode glue (dec_moe.cuh)
    dec_moe = (repo_root / "src/models/qwen4exp/kernels/dec_moe.cuh").read_text(encoding="utf-8")
    m_pairs = re.search(r"#define\s+DM_PAIRS\(X\)\s+((?:.*\\\n)*.*)", dec_moe)
    if not m_pairs:
        raise RuntimeError("Could not parse DM_PAIRS from dec_moe.cuh")
    pairs = {(int(a), int(b)) for a, b in re.findall(r"X\(\s*(\d+)\s*,\s*(\d+)\s*\)", m_pairs.group(1))}

    m_mix = re.search(r"#define\s+DM_MIX\(X\)\s+((?:.*\\\n)*.*)", dec_moe)
    mix = (
        {(int(a), int(b), int(c)) for a, b, c in re.findall(r"X\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", m_mix.group(1))}
        if m_mix
        else set()
    )

    # 2. Dense Tensor Core (dense_tc.cu) & Native MMVQ (native_mmvq.cu)
    dense_tc = (repo_root / "src/models/qwen4exp/kernels/dense_tc.cu").read_text(encoding="utf-8")
    m_dtc = re.search(r"bool\s+dense_tc_type_on\s*\([^{]+\{(.*?)\n\}", dense_tc, flags=re.S)
    if not m_dtc:
        raise RuntimeError("Could not parse dense_tc_type_on from dense_tc.cu")
    dtc_types = {int(x) for x in re.findall(r"\bt\s*==\s*(\d+)\s*\?", m_dtc.group(1))}
    if not dtc_types:
        raise RuntimeError("No type IDs extracted from dense_tc_type_on in dense_tc.cu")

    mmvq_src = (repo_root / "src/kernels/cuda/native_mmvq.cu").read_text(encoding="utf-8")
    m_mmvq = re.search(r"bool\s+native_mmvq_supported\s*\([^{]+\{(.*?)\}", mmvq_src, flags=re.S)
    if not m_mmvq:
        raise RuntimeError("Could not parse native_mmvq_supported from native_mmvq.cu")
    mmvq_types = {int(x) for x in re.findall(r"ggml_type\s*==\s*(\d+)", m_mmvq.group(1))}

    # 3. MoE Prefill fused kernels (moe_fused_iq.cu)
    fused_iq = (repo_root / "src/models/qwen4exp/prefill/moe_fused_iq.cu").read_text(encoding="utf-8")
    t_alias: dict[str, int] = {}
    for sym, gname in re.findall(r"(T_[A-Z0-9_]+)\s*=\s*GGML_TYPE_([A-Z0-9_]+)", fused_iq):
        if gname in NAME_TO_TYPE:
            t_alias[sym] = NAME_TO_TYPE[gname]
    v2_gu = {t_alias[s] for s in re.findall(r"setup_v2<(T_[A-Z0-9_]+),\s*true>", fused_iq) if s in t_alias}
    v2_down_all = {t_alias[s] for s in re.findall(r"setup_v2<(T_[A-Z0-9_]+),\s*false>", fused_iq) if s in t_alias}
    v2_extra_down = v2_down_all - v2_gu
    v1_gu = {t_alias[s] for s in re.findall(r"setup_one<(T_[A-Z0-9_]+),\s*true>", fused_iq) if s in t_alias}
    m_fmix = re.search(r"#define\s+FUSED_MIX\(X\)\s+((?:.*\\\n)*.*)", fused_iq)
    fused_mix = (
        {
            (t_alias[a], t_alias[b])
            for a, b in re.findall(r"X\(\s*(T_[A-Z0-9_]+)\s*,\s*(T_[A-Z0-9_]+)\s*\)", m_fmix.group(1))
            if a in t_alias and b in t_alias
        }
        if m_fmix
        else set()
    )
    if not v2_gu or not v1_gu:
        raise RuntimeError("Could not parse setup_v2/setup_one format tables from moe_fused_iq.cu")

    # 4. LM Head / Verify Head (native_head.cpp & record_head.cpp)
    # Note: NativeHead::plan_bytes requires native_mmvq_supported(tensor->type), so BF16 is NOT loadable.
    native_head = (repo_root / "src/models/qwen4exp/decode/native_head.cpp").read_text(encoding="utf-8")
    rec_head = (repo_root / "src/models/qwen4exp/decode/verify/record_head.cpp").read_text(encoding="utf-8")
    vhead_1beat: set[int] = set()
    vhead_2beat: set[int] = set()
    for m in re.finditer(r"type(?:\(\))?\s*==\s*(\d+)\s*&&[^)\n]*q6k_vhead_supported", native_head + "\n" + rec_head):
        vhead_1beat.add(int(m.group(1)))
    for m in re.finditer(r"type\(\)\s*==\s*(\d+)\s*&&[^)\n]*q5k_head_supported", rec_head):
        vhead_2beat.add(int(m.group(1)))
    if "q80p_vhead(" in rec_head:
        vhead_2beat.add(NAME_TO_TYPE["Q8_0"])
    vhead_i8p = ("load_i8(" in native_head) and ("i8p_vhead(" in rec_head)
    if not vhead_1beat:
        raise RuntimeError("Could not parse 1-beat verify head type from native_head.cpp / record_head.cpp")

    # 5. External / embedded Engram PLE table (ngram.cpp PleTable::open)
    ngram_src = (repo_root / "src/models/qwen4exp/kernels/ngram.cpp").read_text(encoding="utf-8")
    if "PleTable::open" not in ngram_src:
        raise RuntimeError("Could not locate PleTable::open in ngram.cpp")
    ple_body = ngram_src.split("PleTable::open", 1)[1]
    ple_types = {
        NAME_TO_TYPE[name]
        for name in re.findall(r'std::strcmp\(t->type_name\(\),\s*"([A-Z0-9_]+)"\)\s*==\s*0', ple_body)
        if name in NAME_TO_TYPE
    }
    if not ple_types:
        raise RuntimeError("Could not parse supported PleFormat list from ngram.cpp")

    return KernelFastpathTables(
        dm_pairs=frozenset(pairs),
        dm_mix=frozenset(mix),
        dense_tc_types=frozenset(dtc_types),
        native_mmvq_types=frozenset(mmvq_types),
        prefill_v2_gu=frozenset(v2_gu),
        prefill_v2_extra_down=frozenset(v2_extra_down),
        prefill_v1_gu=frozenset(v1_gu),
        prefill_fused_mix=frozenset(fused_mix),
        vhead_1beat_types=frozenset(vhead_1beat),
        vhead_2beat_spec_types=frozenset(vhead_2beat),
        vhead_i8p_supported=vhead_i8p,
        ple_supported_types=frozenset(ple_types),
    )


def _read_gguf_stream(
    f: io.BufferedReader | io.BytesIO, base_offset: int = 0
) -> tuple[dict[str, Any], dict[str, tuple[int, list[int]]]]:
    """Read GGUF v2/v3 metadata and tensor (type_id, shape) map from an open file at base_offset."""
    f.seek(base_offset)
    hdr = f.read(24)
    if len(hdr) < 24:
        raise ValueError("Truncated GGUF header")
    magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", hdr)
    if magic != GGUF_MAGIC or version not in (2, 3):
        raise ValueError(f"Invalid GGUF magic/version: {magic:#x} v{version}")

    def read_str() -> str:
        (ln,) = struct.unpack("<Q", f.read(8))
        return f.read(ln).decode("utf-8", errors="replace")

    def read_val(vtype: int) -> Any:
        kind, sz = GGUF_META[vtype]
        if kind == "string":
            return read_str()
        if kind == "array":
            et, cnt = struct.unpack("<IQ", f.read(12))
            ekind, esz = GGUF_META[et]
            if esz is not None and cnt > 64:
                f.seek(esz * cnt, io.SEEK_CUR)
                return f"<array[{cnt}]>"
            if ekind == "string" and cnt > 64:
                for _ in range(cnt):
                    (sln,) = struct.unpack("<Q", f.read(8))
                    f.seek(sln, io.SEEK_CUR)
                return f"<str_array[{cnt}]>"
            return [read_val(et) for _ in range(cnt)]
        fmt = {
            "u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h",
            "u32": "<I", "i32": "<i", "f32": "<f", "bool": "<?",
            "u64": "<Q", "i64": "<q", "f64": "<d",
        }[kind]
        return struct.unpack(fmt, f.read(sz))[0]

    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        k = read_str()
        (vt,) = struct.unpack("<I", f.read(4))
        meta[k] = read_val(vt)

    tensors: dict[str, tuple[int, list[int]]] = {}
    for _ in range(n_tensors):
        name = read_str()
        (nd,) = struct.unpack("<I", f.read(4))
        dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        tid, _off = struct.unpack("<IQ", f.read(12))
        tensors[name] = (tid, dims)
    return meta, tensors


def expand_gguf_shards(path: pathlib.Path) -> list[pathlib.Path]:
    """Expand `*-00001-of-0000N.gguf` (or any shard index) to the complete ordered shard list."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    prefix, _cur, total_s = m.group(1), int(m.group(2)), int(m.group(3))
    shards: list[pathlib.Path] = []
    for idx in range(1, total_s + 1):
        sp = path.with_name(f"{prefix}-{idx:05d}-of-{total_s:05d}.gguf")
        if not sp.is_file():
            raise FileNotFoundError(f"Missing split GGUF shard {idx}/{total_s}: {sp}")
        shards.append(sp)
    return shards


def inspect_tensors(
    tensors: dict[str, tuple[int, list[int]]],
    expert_layers: dict[int, tuple[int, int, int]] | None,
    tables: KernelFastpathTables,
    n_ff: int = 512,
    ple_override_type: int | None = None,
    ple_embedded: bool = True,
    head_i8_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate fastpath coverage across MoE decode, MoE prefill, dense_tc/shexp/indexer, LM head, and PLE."""
    moe_missing_tensors: list[str] = []
    if expert_layers is None:
        expert_layers = {}
        layer_ids = sorted(
            {
                int(m.group(1))
                for name in tensors
                if (m := re.match(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps\.weight$", name))
            }
        )
        for l in layer_ids:
            g_entry = tensors.get(f"blk.{l}.ffn_gate_exps.weight")
            u_entry = tensors.get(f"blk.{l}.ffn_up_exps.weight")
            d_entry = tensors.get(f"blk.{l}.ffn_down_exps.weight")
            if g_entry is None or d_entry is None:
                missing = [
                    f"blk.{l}.ffn_{role}_exps.weight"
                    for role, ent in (("gate", g_entry), ("down", d_entry))
                    if ent is None
                ]
                moe_missing_tensors.extend(missing)
                continue
            gt = g_entry[0]
            ut = u_entry[0] if u_entry is not None else gt
            dt = d_entry[0]
            expert_layers[l] = (gt, ut, dt)

    moe_decode_hits = 0
    moe_decode_fallbacks: list[str] = []
    moe_prefill_modes: dict[str, int] = {
        "v2_fused_iq": 0,
        "v2_fused_iq_partial": 0,
        "v1_native_iq": 0,
        "mmq_pointer_table": 0,
    }

    for l in sorted(expert_layers):
        gt, ut, dt = expert_layers[l]
        ok_dm = ((gt, dt) in tables.dm_pairs) if gt == ut else ((gt, ut, dt) in tables.dm_mix)
        if ok_dm:
            moe_decode_hits += 1
        else:
            moe_decode_fallbacks.append(f"blk.{l} ({type_name(gt)}/{type_name(ut)} -> {type_name(dt)})")

        v2_gu_ok = (gt == ut) and (gt in tables.prefill_v2_gu)
        v2_d_ok = (dt in tables.prefill_v2_extra_down) or (n_ff % 256 == 0 and dt in tables.prefill_v2_gu)
        v1_gu_ok = ((gt == ut) and (gt in tables.prefill_v1_gu)) or ((gt != ut) and ((gt, ut) in tables.prefill_fused_mix))
        v1_d_ok = (dt in tables.prefill_v2_extra_down) or (n_ff % 256 == 0 and dt in tables.prefill_v1_gu)

        if v2_gu_ok and v2_d_ok:
            moe_prefill_modes["v2_fused_iq"] += 1
        elif v2_gu_ok or v2_d_ok:
            # native_v2_covers() returns OR: one projection runs on v2_kernel while the other runs v1_native_iq or MMQ
            moe_prefill_modes["v2_fused_iq_partial"] += 1
        elif v1_gu_ok and v1_d_ok:
            moe_prefill_modes["v1_native_iq"] += 1
        else:
            moe_prefill_modes["mmq_pointer_table"] += 1

    attn_dense_sufs = (
        ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
    )
    shexp_sufs = (
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
    )
    indexer_sufs = (
        ".indexer.q_proj.weight", ".indexer.k_proj.weight",
    )

    dense_hits = 0
    dense_bf16 = 0
    dense_fallbacks: list[str] = []
    shexp_mmvq_hits = 0
    shexp_dtc_capable = 0
    shexp_invalid: list[str] = []
    indexer_invalid: list[str] = []

    bf16_tid = NAME_TO_TYPE["BF16"]
    for name, (tid, _dims) in sorted(tensors.items()):
        if not name.startswith("blk."):
            continue
        if any(name.endswith(s) for s in attn_dense_sufs):
            if tid in tables.dense_tc_types:
                dense_hits += 1
            elif tid == bf16_tid:
                dense_bf16 += 1
            else:
                dense_fallbacks.append(f"{name} ({type_name(tid)})")
        elif any(name.endswith(s) for s in shexp_sufs):
            # On sm_89 (BASALT_CUDA_CC < 90), shared_expert_dtc_enabled() (shared_expert.cu:98-114) returns false
            # by default so shared_expert runs concurrently on high-priority side stream sh_hi_ via native_mmvq
            # without monopolizing dynamic smem alongside main-stream dec_moe_glue. Real packs also use legacy
            # formats such as Q4_0 / Q5_0 on ffn_down_shexp.weight (layer.cpp:376). Thus all 17 quantized formats
            # in native_mmvq_supported are first-class green hits, while BF16 / F16 / Q2_K are rejected at load.
            if tid in tables.native_mmvq_types:
                shexp_mmvq_hits += 1
                if tid in tables.dense_tc_types:
                    shexp_dtc_capable += 1
            else:
                shexp_invalid.append(f"{name} ({type_name(tid)})")
        elif any(name.endswith(s) for s in indexer_sufs):
            # QSA Indexer q_proj/k_proj must remain unquantized BF16 (layer.cpp:1028).
            if tid != bf16_tid:
                indexer_invalid.append(f"{name} ({type_name(tid)})")

    head_tid = tensors["output.weight"][0] if "output.weight" in tensors else None
    head_type_label: str
    if head_i8_meta is not None:
        h_in = int(head_i8_meta.get("in") or 0)
        h_out = int(head_i8_meta.get("out") or 0)
        head_type_label = "HEAD_I8"
        if tables.vhead_i8p_supported and h_in == 2048 and h_out > 0 and h_out % 128 == 0:
            head_tier = "i8p_bitplane_vhead"
            head_ok = True
        else:
            head_tier = "UNSUPPORTED"
            head_ok = False
    elif head_tid is None:
        head_type_label = "MISSING"
        head_tier = "MISSING"
        head_ok = False
    elif head_tid in tables.vhead_1beat_types:
        head_type_label = type_name(head_tid)
        head_tier = "1beat_16col_vhead"
        head_ok = True
    elif head_tid in tables.vhead_2beat_spec_types:
        head_type_label = type_name(head_tid)
        head_tier = "2beat_2x8_specialized_head"
        head_ok = True
    elif head_tid in tables.native_mmvq_types:
        head_type_label = type_name(head_tid)
        head_tier = "2beat_native_mmvq_fallback"
        head_ok = False
    else:
        head_type_label = type_name(head_tid)
        head_tier = "UNSUPPORTED"
        head_ok = False

    ple_tid = ple_override_type
    if ple_tid is None and "per_layer_token_embd.weight" in tensors:
        ple_tid = tensors["per_layer_token_embd.weight"][0]

    if ple_tid is not None:
        ple_ok = ple_tid in tables.ple_supported_types
        ple_label = type_name(ple_tid)
    elif not ple_embedded:
        ple_ok = False
        ple_label = "EXTERNAL_REQUIRED"
    else:
        ple_ok = True
        ple_label = "NONE"

    warnings: list[str] = []
    if moe_missing_tensors:
        warnings.append(
            f"Incomplete MoE routed-expert layer(s) missing required tensor(s): {', '.join(moe_missing_tensors[:5])}"
        )
    if len(expert_layers) == 0:
        warnings.append("Pack contains 0 MoE routed-expert layers (invalid or incomplete Qwen4 MoE artifact)")
    if moe_decode_fallbacks:
        warnings.append(
            f"MoE decode fell off 40-layer dec_moe_glue on {len(moe_decode_fallbacks)} layer(s): "
            f"{', '.join(moe_decode_fallbacks[:5])}"
        )
    if dense_fallbacks:
        warnings.append(
            f"GDN/QSA dense projection misses dense_tc/BF16 fastpath on {len(dense_fallbacks)} tensor(s): "
            f"{', '.join(dense_fallbacks[:5])}"
        )
    if shexp_invalid:
        warnings.append(
            f"Shared expert 2D weights must be quantized (native_mmvq_supported; BF16/F16 rejected at load): "
            f"{', '.join(shexp_invalid[:5])}"
        )
    if indexer_invalid:
        warnings.append(
            f"QSA indexer.{{q,k}}_proj.weight must remain unquantized BF16 (rejected by layer.cpp): "
            f"{', '.join(indexer_invalid[:5])}"
        )
    if head_i8_meta is not None:
        if not head_ok:
            warnings.append("meta.head_i8 does not match i8p_head contract (requires n_in == 2048 and n_out % 128 == 0)")
    elif head_tid is None:
        warnings.append("output.weight is MISSING from inspected GGUF/pack header(s)")
    elif head_tier == "UNSUPPORTED":
        warnings.append(
            f"output.weight ({type_name(head_tid)}) is UNSUPPORTED by NativeHead (must be in native_mmvq_supported; BF16 is rejected)"
        )
    elif not head_ok:
        warnings.append(
            f"output.weight ({type_name(head_tid)}) misses specialized q6k_vhead (1-beat 1..16) / q80_vhead / q5k_head / i8p_vhead fastpaths"
        )
    if ple_tid is not None and not ple_ok:
        warnings.append(
            f"per_layer_token_embd.weight ({type_name(ple_tid)}) is not supported by PleTable::open "
            f"{sorted(type_name(x) for x in tables.ple_supported_types)}"
        )
    elif ple_tid is None and not ple_embedded:
        warnings.append(
            "Pack has ple.embedded=false (--no-ple) and no --ple-model was supplied for external PleTable audit"
        )

    return {
        "n_moe_layers": len(expert_layers),
        "moe_decode_glue_hits": moe_decode_hits,
        "moe_decode_fallbacks": moe_decode_fallbacks,
        "moe_prefill_modes": moe_prefill_modes,
        "dense_tc_hits": dense_hits,
        "dense_bf16_hits": dense_bf16,
        "dense_fallbacks": dense_fallbacks,
        "shexp_mmvq_hits": shexp_mmvq_hits,
        "shexp_dtc_capable": shexp_dtc_capable,
        "shexp_invalid": shexp_invalid,
        "indexer_invalid": indexer_invalid,
        "output_head_type": head_type_label,
        "output_head_tier": head_tier,
        "output_head_fastpath": head_ok,
        "ple_type": ple_label,
        "ple_fastpath": ple_ok,
        "all_fastpaths_hit": len(warnings) == 0,
        "warnings": warnings,
    }


def _tensors_from_basalt_meta(meta_json: dict[str, Any]) -> dict[str, tuple[int, list[int]]]:
    """Extract {tensor_name: (ggml_type_id, shape)} from a .basalt v2 `meta` JSON section."""
    tensors: dict[str, tuple[int, list[int]]] = {}
    for name, info in (meta_json.get("tensors") or {}).items():
        if not isinstance(info, dict):
            continue
        tid = info.get("type_id")
        if tid is None and isinstance(info.get("type"), str):
            tid = NAME_TO_TYPE.get(info["type"])
        if tid is None:
            continue
        shape = [int(d) for d in (info.get("shape") or [])]
        tensors[name] = (int(tid), shape)
    return tensors


def _extract_ple_type(ple_path: pathlib.Path) -> int | None:
    with open(ple_path, "rb") as pf:
        if pf.read(8) == b"BASALTMF":
            pm = ModelFile(str(ple_path))
            if "meta" in pm.sections:
                meta_json = json.loads(pm.read("meta"))
                pt = _tensors_from_basalt_meta(meta_json)
                if "per_layer_token_embd.weight" in pt:
                    return pt["per_layer_token_embd.weight"][0]
            return None
    for sp in expand_gguf_shards(ple_path):
        with open(sp, "rb") as sf:
            _, pt = _read_gguf_stream(sf, 0)
            if "per_layer_token_embd.weight" in pt:
                return pt["per_layer_token_embd.weight"][0]
    return None


def audit_file(
    path: pathlib.Path, ple_path: pathlib.Path | None = None, tables: KernelFastpathTables | None = None
) -> dict[str, Any]:
    if tables is None:
        tables = load_kernel_tables()
    ple_tid = _extract_ple_type(ple_path) if ple_path is not None else None

    with open(path, "rb") as f:
        magic8 = f.read(8)
        if magic8 == b"BASALTMF":
            mf = ModelFile(str(path))
            meta_json = json.loads(mf.read("meta"))
            exp_layers: dict[int, tuple[int, int, int]] | None = None
            if "experts.layout" in mf.sections:
                exp_layers = {}
                for line in mf.read("experts.layout").decode("utf-8").splitlines()[1:]:
                    if line.strip() and not line.startswith("#"):
                        parts = [int(x) for x in line.split()]
                        ut = parts[5] if len(parts) >= 6 else parts[1]
                        exp_layers[parts[0]] = (parts[1], ut, parts[2])
            tensors = _tensors_from_basalt_meta(meta_json)
            g_meta = meta_json.get("gguf_kv") or {}
            n_ff = int(g_meta.get("qwen4exp.expert_feed_forward_length", 512))
            ple_emb = bool((meta_json.get("ple") or {}).get("embedded", "per_layer_token_embd.weight" in tensors))
            hi8 = meta_json.get("head_i8") if isinstance(meta_json.get("head_i8"), dict) and "head_i8" in mf.sections else None
            res = inspect_tensors(
                tensors, exp_layers, tables, n_ff=n_ff, ple_override_type=ple_tid, ple_embedded=ple_emb, head_i8_meta=hi8
            )
            res["format"] = "basalt_v2"
            res["ple_embedded"] = ple_emb
            res["shards_inspected"] = 1
            return res

    shards = expand_gguf_shards(path)
    merged_meta: dict[str, Any] = {}
    merged_tensors: dict[str, tuple[int, list[int]]] = {}
    for sp in shards:
        with open(sp, "rb") as sf:
            s_meta, s_tensors = _read_gguf_stream(sf, 0)
            merged_meta.update(s_meta)
            for tname, tinfo in s_tensors.items():
                if tname in merged_tensors:
                    raise ValueError(f"Duplicate tensor {tname} across split GGUF shards ({sp})")
                merged_tensors[tname] = tinfo

    n_ff = int(merged_meta.get("qwen4exp.expert_feed_forward_length", 512))
    has_ple_meta = any(k.startswith("qwen4exp.ple.") for k in merged_meta)
    ple_emb = ("per_layer_token_embd.weight" in merged_tensors) or (not has_ple_meta)
    res = inspect_tensors(
        merged_tensors, None, tables, n_ff=n_ff, ple_override_type=ple_tid, ple_embedded=ple_emb
    )
    res["format"] = "gguf"
    res["ple_embedded"] = "per_layer_token_embd.weight" in merged_tensors
    res["shards_inspected"] = len(shards)
    return res


def emit_matrix_markdown(tables: KernelFastpathTables | None = None) -> str:
    if tables is None:
        tables = load_kernel_tables()
    by_gu: dict[str, list[str]] = {}
    for gt, dt in sorted(tables.dm_pairs, key=lambda x: (type_name(x[0]), type_name(x[1]))):
        by_gu.setdefault(type_name(gt), []).append(type_name(dt))

    dtc_names = ", ".join(f"`{type_name(t)}`" for t in sorted(tables.dense_tc_types, key=type_name))
    mmvq_only = ", ".join(
        f"`{type_name(t)}`" for t in sorted(tables.native_mmvq_types - tables.dense_tc_types, key=type_name)
    )
    v2_names = ", ".join(f"`{type_name(t)}`" for t in sorted(tables.prefill_v2_gu, key=type_name))
    v1_names = ", ".join(
        f"`{type_name(t)}`" for t in sorted(tables.prefill_v1_gu - tables.prefill_v2_gu, key=type_name)
    )
    fmix_names = ", ".join(
        f"`({type_name(a)}, {type_name(b)})`" for a, b in sorted(tables.prefill_fused_mix)
    )
    extra_d = ", ".join(f"`{type_name(t)}`" for t in sorted(tables.prefill_v2_extra_down, key=type_name))
    mix_str = ", ".join(
        f"`({type_name(a)}, {type_name(b)} -> {type_name(c)})`" for a, b, c in sorted(tables.dm_mix)
    )
    vh1_names = ", ".join(f"`{type_name(t)}`" for t in sorted(tables.vhead_1beat_types, key=type_name))
    vh2_names = ", ".join(f"`{type_name(t)}`" for t in sorted(tables.vhead_2beat_spec_types, key=type_name))
    ple_names = ", ".join(f"`{type_name(t)}`" for t in sorted(tables.ple_supported_types, key=type_name))

    lines = [
        "# Qwen4-35B-A3B 多量化五层算子快路径覆盖矩阵（源码直出）",
        "",
        "> 本文件由 `Basalt-Ada/tools/audit_pack_fastpaths.py --emit-matrix-md` 从内层 C++/CUDA 源码（`dec_moe.cuh`、`dense_tc.cu`、`native_mmvq.cu`、`moe_fused_iq.cu`、`native_head.cpp`/`record_head.cpp`、`ngram.cpp`）自动解析生成；请勿手改表格。",
        "",
        "## 1. 五层核心子系统快路径总表（`sm_89` RTX 4070 · `2048×512` · `NE=256`）",
        "",
        "| 子系统层级 | 源码真值位置 | 已编译快路径格式白名单 | 特殊约束 / 未命中行为 |",
        "| :--- | :--- | :--- | :--- |",
        f"| **1. 稠密投影、共享专家与 Indexer (`dense_tc` / `sh_hi_`)** | `qwen4exp/kernels/dense_tc.cu` · `shared_expert.cu` · `decode/layer.cpp` | `attn_*`/`ssm_out`: {dtc_names}（**{len(tables.dense_tc_types)}** 种）+ 常驻 `BF16`；`ffn_*_shexp`: `sm_89` 默认全走侧流 `sh_hi_` `native_mmvq`（支持全部 **{len(tables.native_mmvq_types)}** 种量化格式：上述 {len(tables.dense_tc_types)} 种 + {mmvq_only}；显式 `BASALT_SH_DTC=1` 时前 {len(tables.dense_tc_types)} 种可切 `dense_tc`）；`indexer.{{q,k}}_proj`: **仅限 `BF16`** | `ffn_*_shexp.weight` **严禁 `BF16` / `Q2_K`**（`sform_of`/`native_of` 拒绝非 `native_mmvq_supported` 格式）；`indexer.{{q,k}}_proj.weight` **严禁量化**；`dense_tc` 须 4B 对齐 |",
        f"| **2. MoE Decode 融合胶水 (`dec_moe_glue`)** | `qwen4exp/kernels/dec_moe.cuh` (`DM_PAIRS` / `DM_MIX`) | **{len(tables.dm_pairs)}** 组同构 `(Gate=Up, Down)` 二元组（见下表）+ **{len(tables.dm_mix)}** 组异构 `Gate!=Up` 三元组 {mix_str} | `dm_formats_built()` 返回 `false`，静默退回非融合分步路由（每窗多出 80 次启动与跨流事件同步） |",
        f"| **3. MoE Prefill 融合核 (`moe_fused_iq`)** | `qwen4exp/prefill/moe_fused_iq.cu` | `v2_kernel` (`cp.async`, Gate/Up 与 Down 独立按 `OR` 准入): Gate/Up {v2_names}，Down 同集合（需 `n_ff % 256 == 0`）+ {extra_d}；`native_kernel`: 同构增加 {v1_names} 及异构 `FUSED_MIX` {fmix_names}；其余 `K-quants` 走 `MMQ point_group` | 非 `v2`/`native` 组合自动回退至原位 48 项指针表 `MMQ point_group`（功能无损，但 `IQ2/IQ3` 漏配会损失 `v2` 吞吐） |",
        f"| **4. 词表验证头 (`vhead` 1..16 列)** | `decode/native_head.cpp` · `verify/record_head.cpp` | **单拍 `1..16` 列**: {vh1_names}（`q6k_vhead` INT8 TC 粗筛 + 精确重打分 / `q6k_head_mmvq`）；**双拍 `2×8` 列专用核**: {vh2_names}（`q80p_vhead` 位平面 / `q5k_head_mmvq`）+ `head_i8`（`i8p_vhead` W8A8 位平面 + `>8` 列 `i8_gemm_ada`） | `NativeHead` 仅接受 `native_mmvq_supported` 的 **{len(tables.native_mmvq_types)} 种量化格式**（**`output.weight` 不支持 `BF16`**）；其余量化格式退回通用双拍 `native_mmvq` |",
        f"| **5. 外部共享 Engram 表 (`PleTable`)** | `qwen4exp/kernels/ngram.cpp` (`PleTable::open`) | 支持 {ple_names}（共 **{len(tables.ple_supported_types)}** 种）；生产主力为共享 `Q8_0`（`136 B/row`，`--ple-io direct` `4M` 行缓存 ≈ `544 MiB`） | `--no-ple` 主干包（`ple.embedded=false`）须挂载同源 `--ple-model`（审计时亦须显式传入 `--ple-model`） |",
        "",
        "## 2. `DM_PAIRS` 40 层 `dec_moe_glue` 已编译 `(Gate/Up -> Down)` 二元组明细",
        "",
        "| `Gate / Up` 量化类型 | 支持的 `Down` (`n_ff = 512`) 量化类型集合 |",
        "| :--- | :--- |",
    ]
    for gu_name, d_list in by_gu.items():
        d_fmt = ", ".join(f"`{d}`" for d in d_list)
        lines.append(f"| **`{gu_name}`** | {d_fmt} |")

    lines.extend([
        "",
        "## 3. 新量化包入库前必跑审计命令",
        "",
        "```bash",
        "python3 Basalt-Ada/tools/audit_pack_fastpaths.py /mnt/storage/doot/models/basalt/NewPack.basalt \\",
        "  --ple-model /mnt/storage/doot/models/ista-lab-qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf --strict",
        "```",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit Qwen4-35B-A3B quantization fastpath coverage.")
    ap.add_argument("pack", nargs="?", help="Path to .basalt pack or .gguf (single or split shard) file")
    ap.add_argument("--ple-model", help="Optional external --ple-model (.gguf or .basalt)")
    ap.add_argument("--emit-matrix-md", action="store_true", help="Print Markdown support matrix from live C++/CUDA sources")
    ap.add_argument("--json", action="store_true", help="Emit audit result as JSON")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any layer/tensor falls off a compiled fastpath or contract")
    args = ap.parse_args(argv)

    tables = load_kernel_tables()
    if args.emit_matrix_md:
        sys.stdout.write(emit_matrix_markdown(tables))
        return 0

    if not args.pack:
        ap.error("Provide a .basalt/.gguf file path or pass --emit-matrix-md")

    ple_p = pathlib.Path(args.ple_model) if args.ple_model else None
    res = audit_file(pathlib.Path(args.pack), ple_path=ple_p, tables=tables)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"[audit_pack_fastpaths] format={res['format']} moe_layers={res['n_moe_layers']}")
        print(f"  MoE Decode 40L glue : {res['moe_decode_glue_hits']}/{res['n_moe_layers']} layers covered")
        print(f"  MoE Prefill modes   : {res['moe_prefill_modes']}")
        print(
            f"  Dense / Shexp 2D    : dense_tc={res['dense_tc_hits']}, bf16={res['dense_bf16_hits']}, "
            f"dense_fallback={len(res['dense_fallbacks'])}, shexp_mmvq={res['shexp_mmvq_hits']}, "
            f"shexp_invalid={len(res['shexp_invalid'])}, indexer_invalid={len(res['indexer_invalid'])}"
        )
        print(
            f"  Output Head         : {res['output_head_type']} [{res['output_head_tier']}] "
            f"(fastpath={res['output_head_fastpath']})"
        )
        print(f"  PLE / Engram Table  : {res['ple_type']} (fastpath={res['ple_fastpath']})")
        if res["warnings"]:
            for w in res["warnings"]:
                print(f"  [WARN] {w}")
        else:
            print("  [OK] All 5 kernel tiers hit compiled sm_89 fastpaths.")

    if args.strict and not res["all_fastpaths_hit"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
