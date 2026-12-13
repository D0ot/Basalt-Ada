"""Unit tests for serve.engine.env (parity with tests/platform/env_test.cpp)."""
from __future__ import annotations

import io
import unittest
from unittest import mock

from serve.engine.env import (
    env_bool,
    env_enum,
    env_float,
    env_int,
    env_tristate,
    get_env_trimmed,
    reset_env_warnings_for_testing,
)


class EnvParserTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_env_warnings_for_testing()

    def test_unset_and_whitespace_return_defaults(self) -> None:
        e: dict[str, str] = {"EMPTY": "", "WS": "  \t\n "}
        self.assertIsNone(get_env_trimmed("MISSING", e))
        self.assertIsNone(get_env_trimmed("EMPTY", e))
        self.assertIsNone(get_env_trimmed("WS", e))
        self.assertTrue(env_bool("WS", True, e))
        self.assertFalse(env_bool("WS", False, e))

    def test_bool_tokens_and_invalid_warning(self) -> None:
        for tok in ("1", "true", "TRUE", " yes ", "ON", "y", "t"):
            self.assertTrue(env_bool("K", False, {"K": tok}))
        for tok in ("0", "false", "FALSE", " no ", "OFF", "n", "f"):
            self.assertFalse(env_bool("K", True, {"K": tok}))
        buf = io.StringIO()
        with mock.patch("sys.stderr", buf):
            self.assertFalse(env_bool("BASALT_VISION_CPU", False, {"BASALT_VISION_CPU": "foo"}))
            self.assertFalse(env_bool("BASALT_VISION_CPU", False, {"BASALT_VISION_CPU": "foo"}))
        self.assertEqual(buf.getvalue().count("basalt env: warning:"), 1)

    def test_tristate_int_hex_float_and_enum(self) -> None:
        self.assertEqual(env_tristate("T", 0, {"T": "AUTO"}), -1)
        self.assertEqual(env_tristate("T", -1, {"T": "false"}), 0)
        self.assertEqual(env_tristate("T", -1, {"T": "on"}), 1)
        self.assertEqual(env_int("M", 0, 0, 1024, {"M": "0x3f"}), 63)
        self.assertEqual(env_int("M", 0, -100, 100, {"M": "-0x3f"}), -63)
        self.assertEqual(env_int("M", 0, 0, 1024, {"M": "007"}), 7)
        self.assertEqual(env_int("M", 9, 0, 1024, {"M": "12abc"}), 9)
        for bad_int in ("- -5", "+ -5", "+ 5", "0x 10", "1_000", "\u0661\u0662"):
            reset_env_warnings_for_testing()
            self.assertEqual(env_int("BAD_I", -999, -100, 100, {"BAD_I": bad_int}), -999, bad_int)
        self.assertAlmostEqual(env_float("F", 0.1, 0.0, 1.0, {"F": "0.75"}), 0.75)
        self.assertAlmostEqual(env_float("F", 0.1, 0.0, 1.0, {"F": "+.5"}), 0.5)
        self.assertAlmostEqual(env_float("F", 0.1, 0.0, 1.0, {"F": "0e-400"}), 0.0)
        self.assertAlmostEqual(env_float("F", 0.1, 0.0, 1.0, {"F": "nan"}), 0.1)
        for bad_f in ("1.5\x0b", "\x0b1.5", "inf", "-inf", "0x1p2", "1_0.5", "\u0661.\u0665", "1e-400", "1e-324", "1e400"):
            reset_env_warnings_for_testing()
            self.assertAlmostEqual(env_float("BAD_F", -999.0, -100.0, 100.0, {"BAD_F": bad_f}), -999.0, msg=bad_f)
        self.assertEqual(env_enum("H", "listed", [("listed", "listed"), ("whole", "whole")], {"H": "WHOLE"}), "whole")

    def test_child_env_distinguishes_cli_vision_cpu_from_user_env(self) -> None:
        from serve.engine.vision import child_env

        cfg = {"vision": {"in_engine": True, "mode": "cpu"}}
        with mock.patch.dict("os.environ", {}, clear=True):
            e_cli = child_env(cfg)
            self.assertEqual(e_cli.get("BASALT_VISION_CPU"), "1")
            self.assertEqual(e_cli.get("_BASALT_INTERNAL_VISION_CPU"), "1")

        with mock.patch.dict("os.environ", {"BASALT_VISION_CPU": "true", "_BASALT_INTERNAL_VISION_CPU": "1"}, clear=True):
            e_usr = child_env({"vision": {"in_engine": True, "mode": "dynamic"}})
            self.assertEqual(e_usr.get("BASALT_VISION_CPU"), "1")
            self.assertNotIn("_BASALT_INTERNAL_VISION_CPU", e_usr)

        with mock.patch.dict("os.environ", {"BASALT_VISION_CPU": "0"}, clear=True):
            e_override = child_env(cfg)
            self.assertEqual(e_override.get("BASALT_VISION_CPU"), "1")
            self.assertEqual(e_override.get("_BASALT_INTERNAL_VISION_CPU"), "1")

        reset_env_warnings_for_testing()
        buf = io.StringIO()
        with mock.patch("sys.stderr", buf), mock.patch.dict("os.environ", {"BASALT_VISION_CPU": "bogus"}, clear=True):
            e_bad = child_env(cfg)
            self.assertEqual(e_bad.get("BASALT_VISION_CPU"), "1")
            self.assertEqual(e_bad.get("_BASALT_INTERNAL_VISION_CPU"), "1")
        self.assertEqual(buf.getvalue().count("basalt env: warning:"), 1)


if __name__ == "__main__":
    unittest.main()
