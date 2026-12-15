"""Tests for --head-i8 --into PACK.basalt --undo-dir DIR and --roll-back."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import head_i8_attach  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

N_IN = 2048
N_OUT = 256


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    rnd = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u32 + rnd) >> np.uint32(16)).astype("<u2")


def _write_lm_head_safetensors(path: Path, u16: np.ndarray, dtype: str = "BF16") -> None:
    raw = u16.tobytes()
    head = {"lm_head.weight": {"dtype": dtype, "shape": list(u16.shape), "data_offsets": [0, len(raw)]}}
    hb = json.dumps(head).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + raw)


class HeadI8AttachTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = self.t / "qwen4.basalt"
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", b"d" * 64)
        meta = {
            "format": "basalt",
            "version": 2,
            "gguf_kv": {
                "general.architecture": "qwen4exp",
                "qwen4exp.embedding_length": N_IN,
                "qwen4exp.vocab_size": N_OUT,
            },
            "tensors": {},
        }
        w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
        w.close()

        rng = np.random.default_rng(42)
        vals = rng.standard_normal((N_OUT, N_IN), dtype=np.float32) * np.linspace(0.1, 3.0, N_OUT, dtype=np.float32)[:, None]
        vals[7] = 0.0  # all-zero row edge case
        self.u16 = _f32_to_bf16_u16(vals)
        self.ck_dir = self.t / "ck"
        self.ck_dir.mkdir()
        _write_lm_head_safetensors(self.ck_dir / "model-00001-of-00001.safetensors", self.u16)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def args(self, **kw):
        d = dict(into=str(self.pack), head_i8=str(self.ck_dir), undo_dir=str(self.t / "undo"), roll_back=False)
        d.update(kw)
        return type("A", (), d)()

    def test_attach_verifies_codes_scales_and_rolls_back_cleanly(self) -> None:
        before_names = sorted(ModelFile(str(self.pack)).names())
        head_i8_attach.add_head_i8(self.args(), convert.die)
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("head_i8"))
        self.assertTrue(m.verify("meta"))
        meta = json.loads(m.read("meta"))
        rec = meta["head_i8"]
        self.assertEqual((rec["in"], rec["out"], rec["scale"], rec["align"]), (N_IN, N_OUT, "fp32", 256))

        sec = m.read("head_i8")
        self.assertEqual(len(sec), rec["bytes"])
        codes = np.frombuffer(sec, dtype=np.int8, count=N_OUT * N_IN, offset=0).reshape(N_OUT, N_IN)
        scales = np.frombuffer(sec, dtype="<f4", count=N_OUT, offset=rec["scales_offset"])
        exp_codes, exp_scales = head_i8_attach.quantize_bf16_rows_i8(self.u16)
        np.testing.assert_array_equal(codes, exp_codes)
        np.testing.assert_array_equal(scales, exp_scales)
        self.assertEqual(scales[7], 0.0)
        self.assertTrue(np.all(codes[7] == 0))

        # Duplicate attach is refused before touching undo2
        with self.assertRaises(SystemExit):
            head_i8_attach.add_head_i8(self.args(undo_dir=str(self.t / "undo2")), convert.die)

        # Roll-back restores original pack sections identically
        convert.add_dspark(
            type("A", (), dict(into=str(self.pack), dspark=None, undo_dir=str(self.t / "undo"), roll_back=True))()
        )
        self.assertEqual(sorted(ModelFile(str(self.pack)).names()), before_names)

    def test_subnormal_rows_quantize_without_nan_or_overflow(self) -> None:
        # Smallest positive/negative BF16 subnormals (0x0001 / 0x8001): amax / 127 is a positive float32 subnormal
        # whose reciprocal 1 / scale overflows to +inf. Zeros must remain 0 and extremes +/-127.
        u16 = np.zeros((3, 8), dtype="<u2")
        u16[0, 0] = 0x0001
        u16[0, 1] = 0x8001
        u16[1, :] = 0x0000
        u16[2, 0] = 0x3F80  # 1.0
        u16[2, 1] = 0xBF00  # -0.5
        codes, scales = head_i8_attach.quantize_bf16_rows_i8(u16)
        self.assertGreater(float(scales[0]), 0.0)
        self.assertEqual(codes[0, 0], 127)
        self.assertEqual(codes[0, 1], -127)
        self.assertTrue(np.all(codes[0, 2:] == 0))
        self.assertEqual(float(scales[1]), 0.0)
        self.assertTrue(np.all(codes[1] == 0))
        self.assertEqual(codes[2, 0], 127)
        self.assertEqual(codes[2, 1], -64)

    def test_wrong_dtype_and_wrong_shape_are_refused(self) -> None:
        bad_f = self.t / "bad_dtype.safetensors"
        _write_lm_head_safetensors(bad_f, self.u16, dtype="F16")
        with self.assertRaises(SystemExit):
            head_i8_attach.add_head_i8(self.args(head_i8=str(bad_f)), convert.die)

        bad_shape = self.t / "bad_shape.safetensors"
        _write_lm_head_safetensors(bad_shape, self.u16[:200])
        with self.assertRaises(SystemExit):
            head_i8_attach.add_head_i8(self.args(head_i8=str(bad_shape)), convert.die)
        self.assertFalse((self.t / "undo").exists())


if __name__ == "__main__":
    unittest.main()
