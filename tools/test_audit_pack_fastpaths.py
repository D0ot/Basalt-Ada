"""Unit tests for tools/audit_pack_fastpaths.py."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_pack_fastpaths as apf  # noqa: E402
from audit_pack_fastpaths import NAME_TO_TYPE  # noqa: E402
from gguf_reader import GGUF_MAGIC  # noqa: E402
from model_file import ModelWriter  # noqa: E402


def _write_minimal_gguf(path: pathlib.Path, meta_u32: dict[str, int], tensors: list[tuple[str, list[int], int]]) -> None:
    buf = bytearray()
    buf += struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(meta_u32))
    for k, v in meta_u32.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)
    for name, dims, tid in tensors:
        nb = name.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", tid, 0)
    path.write_bytes(bytes(buf))


class AuditPackFastpathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tables = apf.load_kernel_tables()

    def test_live_source_macro_extraction_across_all_5_tiers(self) -> None:
        self.assertIn((23, 20), self.tables.dm_pairs)  # IQ4_XS + IQ4_NL
        self.assertIn((23, 13), self.tables.dm_pairs)  # IQ4_XS + Q5_K (patch 0022)
        self.assertIn((13, 12), self.tables.dm_pairs)  # Q5_K + Q4_K (#66)
        self.assertIn((13, 13), self.tables.dm_pairs)  # Q5_K + Q5_K
        self.assertIn((18, 21), self.tables.dm_pairs)  # IQ3_XXS + IQ3_S (GSQ-RCO)
        self.assertIn((29, 21), self.tables.dm_pairs)  # IQ1_M + IQ3_S (GSQ-RCO)
        self.assertIn((22, 16, 42), self.tables.dm_mix)
        for triple in ((13, 12, 12), (12, 13, 12), (13, 12, 13), (12, 13, 13)):
            self.assertIn(triple, self.tables.dm_mix)
        self.assertEqual(len(self.tables.dense_tc_types), 9)
        self.assertEqual(len(self.tables.native_mmvq_types), 17)
        # dense_tc_types (including IQ3_S = 21) is a strict subset of native_mmvq_types
        self.assertIn(NAME_TO_TYPE["IQ3_S"], self.tables.dense_tc_types)
        self.assertIn(NAME_TO_TYPE["IQ3_S"], self.tables.native_mmvq_types)
        self.assertTrue(self.tables.dense_tc_types.issubset(self.tables.native_mmvq_types))
        # Prefill FUSED_MIX
        self.assertIn((NAME_TO_TYPE["IQ2_S"], NAME_TO_TYPE["IQ2_XXS"]), self.tables.prefill_fused_mix)
        # LM Head: Q6_K is 1-beat 1..16, Q8_0 & Q5_K are 2-beat 2x8 specialized, BF16 is NOT supported
        self.assertEqual(self.tables.vhead_1beat_types, frozenset({NAME_TO_TYPE["Q6_K"]}))
        self.assertEqual(
            self.tables.vhead_2beat_spec_types,
            frozenset({NAME_TO_TYPE["Q8_0"], NAME_TO_TYPE["Q5_K"]}),
        )
        self.assertTrue(self.tables.vhead_i8p_supported)
        self.assertNotIn(NAME_TO_TYPE["BF16"], self.tables.native_mmvq_types)
        # PleTable::open supports all 5 formats
        self.assertEqual(
            self.tables.ple_supported_types,
            frozenset({NAME_TO_TYPE[n] for n in ("IQ4_NL", "Q5_0", "Q5_1", "Q8_0", "BF16")}),
        )

    def test_production_pack_profiles_and_iq3s_shexp_hit_all_fastpaths(self) -> None:
        tensors: dict[str, tuple[int, list[int]]] = {
            "output.weight": (NAME_TO_TYPE["Q6_K"], [2048, 248320]),
        }
        exp_layers = {
            0: (NAME_TO_TYPE["IQ3_XXS"], NAME_TO_TYPE["IQ3_XXS"], NAME_TO_TYPE["IQ3_S"]),
            1: (NAME_TO_TYPE["IQ2_S"], NAME_TO_TYPE["IQ2_XXS"], NAME_TO_TYPE["Q2_0"]),  # FUSED_MIX + v2 partial down
            2: (NAME_TO_TYPE["IQ4_XS"], NAME_TO_TYPE["IQ4_XS"], NAME_TO_TYPE["Q5_K"]),
            3: (NAME_TO_TYPE["Q5_K"], NAME_TO_TYPE["Q5_K"], NAME_TO_TYPE["Q6_K"]),
        }
        shexp_down_types = ("Q4_0", "Q5_0", "IQ3_XXS", "Q6_K")
        for l in range(4):
            # On sm_89 (shared_expert_dtc_enabled() == false by default), all 17 native_mmvq_supported types
            # (including IQ3_S, Q4_0, Q5_0, IQ3_XXS; see layer.cpp:376) pass green on side stream sh_hi_.
            tensors[f"blk.{l}.ffn_gate_shexp.weight"] = (NAME_TO_TYPE["IQ3_S"], [2048, 512])
            tensors[f"blk.{l}.ffn_up_shexp.weight"] = (NAME_TO_TYPE["Q4_K"], [2048, 512])
            tensors[f"blk.{l}.ffn_down_shexp.weight"] = (NAME_TO_TYPE[shexp_down_types[l]], [512, 2048])
            if l == 3:
                tensors[f"blk.{l}.attn_q.weight"] = (NAME_TO_TYPE["Q5_K"], [2048, 8192])
                tensors[f"blk.{l}.attn_k.weight"] = (NAME_TO_TYPE["BF16"], [2048, 512])
                tensors[f"blk.{l}.attn_v.weight"] = (NAME_TO_TYPE["Q8_0"], [2048, 512])
                tensors[f"blk.{l}.attn_output.weight"] = (NAME_TO_TYPE["Q5_K"], [4096, 2048])
                tensors[f"blk.{l}.indexer.q_proj.weight"] = (NAME_TO_TYPE["BF16"], [2048, 512])
                tensors[f"blk.{l}.indexer.k_proj.weight"] = (NAME_TO_TYPE["BF16"], [2048, 128])
            else:
                tensors[f"blk.{l}.attn_qkv.weight"] = (NAME_TO_TYPE["Q4_K"], [2048, 6144])
                tensors[f"blk.{l}.attn_gate.weight"] = (NAME_TO_TYPE["Q4_K"], [2048, 4096])
                tensors[f"blk.{l}.ssm_out.weight"] = (NAME_TO_TYPE["Q5_K"], [4096, 2048])

        res = apf.inspect_tensors(
            tensors, exp_layers, self.tables, n_ff=512, ple_override_type=NAME_TO_TYPE["Q5_0"]
        )
        self.assertTrue(res["all_fastpaths_hit"], res["warnings"])
        self.assertEqual(res["shexp_mmvq_hits"], 12)
        self.assertEqual(res["shexp_dtc_capable"], 9)
        self.assertEqual(res["dense_fallbacks"], [])
        self.assertEqual(res["moe_decode_glue_hits"], 4)
        self.assertEqual(res["moe_prefill_modes"]["v2_fused_iq"], 1)
        self.assertEqual(res["moe_prefill_modes"]["v2_fused_iq_partial"], 1)
        self.assertEqual(res["moe_prefill_modes"]["mmq_pointer_table"], 2)
        self.assertEqual(res["output_head_tier"], "1beat_16col_vhead")

    def test_strict_fail_closed_on_bf16_head_bf16_shexp_quant_indexer_missing_ple_and_empty_moe(self) -> None:
        tensors = {
            "output.weight": (NAME_TO_TYPE["BF16"], [2048, 248320]),
            "blk.0.attn_qkv.weight": (NAME_TO_TYPE["Q4_0"], [2048, 6144]),  # Q4_0 misses dense_tc on GDN/QSA
            "blk.0.ffn_gate_shexp.weight": (NAME_TO_TYPE["BF16"], [2048, 512]),
            "blk.0.ffn_down_shexp.weight": (NAME_TO_TYPE["Q2_K"], [512, 2048]),  # Q2_K not in native_mmvq_supported
            "blk.3.indexer.q_proj.weight": (NAME_TO_TYPE["Q8_0"], [2048, 512]),
        }
        res = apf.inspect_tensors(
            tensors, {}, self.tables, n_ff=512, ple_override_type=None, ple_embedded=False
        )
        self.assertFalse(res["all_fastpaths_hit"])
        self.assertEqual(res["output_head_tier"], "UNSUPPORTED")
        self.assertEqual(len(res["dense_fallbacks"]), 1)
        self.assertEqual(len(res["shexp_invalid"]), 2)
        self.assertEqual(len(res["indexer_invalid"]), 1)
        self.assertFalse(res["ple_fastpath"])
        joined = " | ".join(res["warnings"])
        self.assertIn("0 MoE", joined)
        self.assertIn("UNSUPPORTED", joined)
        self.assertIn("ple.embedded=false", joined)

        res_missing_head = apf.inspect_tensors(
            {}, {0: (NAME_TO_TYPE["Q4_K"], NAME_TO_TYPE["Q4_K"], NAME_TO_TYPE["Q6_K"])}, self.tables
        )
        self.assertFalse(res_missing_head["all_fastpaths_hit"])
        self.assertEqual(res_missing_head["output_head_type"], "MISSING")

        res_missing_down = apf.inspect_tensors(
            {
                "output.weight": (NAME_TO_TYPE["Q6_K"], [2048, 248320]),
                "blk.0.ffn_gate_exps.weight": (NAME_TO_TYPE["Q4_K"], [2048, 512, 256]),
            },
            None,
            self.tables,
        )
        self.assertFalse(res_missing_down["all_fastpaths_hit"])
        self.assertIn("blk.0.ffn_down_exps.weight", " | ".join(res_missing_down["warnings"]))

    def test_split_gguf_shard_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "model-00001-of-00002.gguf"
            p2 = pathlib.Path(td) / "model-00002-of-00002.gguf"
            _write_minimal_gguf(
                p1,
                {"qwen4exp.expert_feed_forward_length": 512},
                [
                    ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], NAME_TO_TYPE["Q4_K"]),
                    ("blk.0.ffn_up_exps.weight", [2048, 512, 256], NAME_TO_TYPE["Q4_K"]),
                    ("blk.0.ffn_down_exps.weight", [512, 2048, 256], NAME_TO_TYPE["Q6_K"]),
                ],
            )
            _write_minimal_gguf(
                p2,
                {},
                [("output.weight", [2048, 248320], NAME_TO_TYPE["Q5_K"])],
            )
            res = apf.audit_file(p1, tables=self.tables)
            self.assertEqual(res["shards_inspected"], 2)
            self.assertTrue(res["all_fastpaths_hit"], res["warnings"])
            self.assertEqual(res["output_head_type"], "Q5_K")
            self.assertEqual(res["output_head_tier"], "2beat_2x8_specialized_head")

    def test_basalt_v2_pack_and_basalt_ple_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_p = pathlib.Path(td) / "model.basalt"
            ple_p = pathlib.Path(td) / "ple.basalt"

            w = ModelWriter(str(pack_p))
            meta = {
                "ple": {"embedded": False},
                "gguf_kv": {"qwen4exp.expert_feed_forward_length": 512},
                "tensors": {
                    "output.weight": {"type": "Q6_K", "type_id": NAME_TO_TYPE["Q6_K"], "shape": [2048, 248320]},
                    "blk.0.attn_qkv.weight": {"type": "Q4_K", "type_id": NAME_TO_TYPE["Q4_K"], "shape": [2048, 8192]},
                    "blk.0.ffn_gate_shexp.weight": {"type": "Q8_0", "type_id": NAME_TO_TYPE["Q8_0"], "shape": [2048, 512]},
                    "blk.3.indexer.q_proj.weight": {"type": "BF16", "type_id": NAME_TO_TYPE["BF16"], "shape": [2048, 512]},
                },
            }
            w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
            w.add_bytes("experts.layout", b"# experts v5\n0 23 12 0 1703936\n1 22 42 1703936 800000 16\n")
            # Raw tensor payload bytes (not a GGUF file header) in the `gguf` section, matching real .basalt v2 packs.
            w.add_bytes("gguf", b"\x11\x63\xc0\x75" * 16)
            w.close()

            wp = ModelWriter(str(ple_p))
            ple_meta = {
                "tensors": {
                    "per_layer_token_embd.weight": {
                        "type": "Q8_0",
                        "type_id": NAME_TO_TYPE["Q8_0"],
                        "shape": [128, 16000000],
                    }
                }
            }
            wp.add_bytes("meta", json.dumps(ple_meta).encode("utf-8"))
            wp.add_bytes("gguf", b"\x00" * 64)
            wp.close()

            res_no_ple = apf.audit_file(pack_p, tables=self.tables)
            self.assertEqual(res_no_ple["format"], "basalt_v2")
            self.assertFalse(res_no_ple["all_fastpaths_hit"])
            self.assertEqual(res_no_ple["ple_type"], "EXTERNAL_REQUIRED")

            res = apf.audit_file(pack_p, ple_path=ple_p, tables=self.tables)
            self.assertTrue(res["all_fastpaths_hit"], res["warnings"])
            self.assertEqual(res["n_moe_layers"], 2)
            self.assertEqual(res["moe_decode_glue_hits"], 2)
            self.assertEqual(res["output_head_tier"], "1beat_16col_vhead")
            self.assertEqual(res["ple_type"], "Q8_0")

            # A head_i8-only .basalt v2 pack (no output.weight in gguf) hits i8p_bitplane_vhead
            pack_i8 = pathlib.Path(td) / "model_head_i8.basalt"
            wi8 = ModelWriter(str(pack_i8))
            meta_i8 = dict(meta)
            meta_i8["tensors"] = {k: v for k, v in meta["tensors"].items() if k != "output.weight"}
            meta_i8["head_i8"] = {"section": "head_i8", "in": 2048, "out": 248320, "scales_offset": 2048 * 248320}
            wi8.add_bytes("meta", json.dumps(meta_i8).encode("utf-8"))
            wi8.add_bytes("head_i8", b"\x00" * 256)
            wi8.add_bytes("experts.layout", b"# experts v5\n0 23 12 0 1703936\n")
            wi8.add_bytes("gguf", b"\x00" * 64)
            wi8.close()
            res_i8 = apf.audit_file(pack_i8, ple_path=ple_p, tables=self.tables)
            self.assertTrue(res_i8["all_fastpaths_hit"], res_i8["warnings"])
            self.assertEqual(res_i8["output_head_type"], "HEAD_I8")
            self.assertEqual(res_i8["output_head_tier"], "i8p_bitplane_vhead")

    def test_emit_matrix_markdown(self) -> None:
        md = apf.emit_matrix_markdown(self.tables)
        self.assertIn("DM_PAIRS", md)
        self.assertIn("dense_tc", md)
        self.assertIn("不支持 `BF16`", md)
        self.assertIn("IQ4_NL", md)
        self.assertGreater(len(md.splitlines()), 20)


if __name__ == "__main__":
    unittest.main()
