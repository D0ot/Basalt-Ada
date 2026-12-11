"""Unit tests for serve.engine.env and --no-ple-model CLI override behavior."""
from __future__ import annotations

import unittest

from serve.config import build_parser, parse_settings, start_items
from serve.engine.env import (
    KNOWN_ENGINE_ENV_KNOBS,
    active_overrides,
    get_bool,
    get_float,
    get_int,
    parse_bool_opt,
    set_vision_cpu,
)


class EnvHelpersTest(unittest.TestCase):
    def test_bool_tokens_match_cpp_contract(self):
        for token in ("1", "true", "TRUE", "on", "ON", "yes", "YES", " 1 ", "2"):
            self.assertIs(parse_bool_opt(token), True, token)
        for token in ("0", "false", "FALSE", "off", "OFF", "no", "NO", " 0 "):
            self.assertIs(parse_bool_opt(token), False, token)
        for bad in (None, "", "   ", "auto", "invalid"):
            self.assertIsNone(parse_bool_opt(bad), bad)

    def test_typed_getters_and_clamping(self):
        environ = {
            "BASALT_BF16_MMA": "on",
            "BASALT_HC_FUSED": "false",
            "BASALT_DTC_MASK": "120",
            "BASALT_DUAL_MTP_TH": "0.35",
            "BASALT_BAD_NUM": "nan",
        }
        self.assertTrue(get_bool("BASALT_BF16_MMA", False, environ))
        self.assertFalse(get_bool("BASALT_HC_FUSED", True, environ))
        self.assertTrue(get_bool("BASALT_MISSING", True, environ))
        self.assertEqual(get_int("BASALT_DTC_MASK", 29, 0, 63, environ), 63)
        self.assertAlmostEqual(get_float("BASALT_DUAL_MTP_TH", -1.0, 0.0, 0.99, environ), 0.35)
        self.assertEqual(get_float("BASALT_BAD_NUM", -1.0, 0.0, 0.99, environ), -1.0)

    def test_vision_cpu_and_active_overrides(self):
        env = {"BASALT_QSA_DEC_TC": " 1 ", "BASALT_GRAMMAR_BENCH": "1", "BASALT_QWEN35_PACK": "/tmp/a"}
        set_vision_cpu(env, True)
        self.assertEqual(
            active_overrides(env),
            [("BASALT_QSA_DEC_TC", "1"), ("BASALT_VISION_CPU", "1")],
        )
        set_vision_cpu(env, False)
        self.assertNotIn("BASALT_VISION_CPU", env)
        self.assertGreaterEqual(len(KNOWN_ENGINE_ENV_KNOBS), 30)

    def test_no_ple_model_cli_override_supersedes_config_ple_model(self):
        ap = build_parser()
        _, _, file_words, cli_words = parse_settings(
            ap,
            ["--no-ple-model"],
            words=["--ple-model", "/models/qwen4-ple.gguf", "--kv", "nvfp4"],
        )
        self.assertEqual(cli_words, ["--no-ple-model"])
        items = start_items(file_words, cli_words)
        self.assertIn("no-ple-model", items)
        self.assertFalse(any(x.startswith("ple-model=") for x in items), items)


if __name__ == "__main__":
    unittest.main()
