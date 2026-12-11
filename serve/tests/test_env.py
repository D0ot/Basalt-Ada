"""Unit tests for serve.engine.env, child_env secret hygiene, and --no-ple-model CLI override behavior."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from serve.config import build_parser, parse_settings, start_items
from serve.engine.env import (
    KNOWN_ENGINE_ENV_KNOBS,
    REDACTED_VALUE,
    active_overrides,
    get_bool,
    get_float,
    get_int,
    is_non_engine_var,
    is_sensitive_name,
    parse_bool_opt,
    redact_for_log,
    set_vision_cpu,
)
from serve.engine.vision import child_env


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

    def test_vision_cpu_zha_knobs_redaction_and_active_overrides(self):
        self.assertEqual(KNOWN_ENGINE_ENV_KNOBS["BASALT_L2_PERSIST"][0], "0")
        for zha_key in (
            "BASALT_BM3_ZHA",
            "BASALT_BM3_ZHA_BUDGET",
            "BASALT_BM3_ZHA_MAX",
            "BASALT_BM3_ZHA_POOL",
            "BASALT_BM3_ZHA_RECENT",
            "BASALT_BM3_ZHA_STICK",
            "BASALT_INK_ZHA",
            "BASALT_INK_ZHA_BUDGET",
            "BASALT_INK_ZHA_MAX",
            "BASALT_INK_ZHA_POOL",
        ):
            self.assertIn(zha_key, KNOWN_ENGINE_ENV_KNOBS)

        self.assertTrue(is_sensitive_name("BASALT_API_KEY"))
        self.assertTrue(is_sensitive_name("BASALT_CUSTOM_BEARER_TOKEN"))
        self.assertFalse(is_sensitive_name("BASALT_API_KEY_FILE"))
        self.assertFalse(is_sensitive_name("BASALT_TOKENIZER_DIR"))
        self.assertFalse(is_sensitive_name("BASALT_ALLOW_EMPTY_AUTHORIZED_KEYS"))
        self.assertEqual(redact_for_log("BASALT_API_KEY", "s3cr3t"), REDACTED_VALUE)
        self.assertTrue(is_non_engine_var("BASALT_API_KEY"))
        self.assertTrue(is_non_engine_var("BASALT_MAX_HTTP_THREADS"))
        self.assertTrue(is_non_engine_var("BASALT_PRECISION_MODE"))

        env = {
            "BASALT_QSA_DEC_TC": " 1 ",
            "BASALT_BM3_ZHA": " /models/bm3.zhar ",
            "BASALT_API_KEY": "do-not-leak",
            "BASALT_MAX_HTTP_THREADS": "128",
            "BASALT_CUSTOM_SECRET": "hidden-value",
            "BASALT_GRAMMAR_BENCH": "1",
            "BASALT_QWEN35_PACK": "/tmp/a",
        }
        set_vision_cpu(env, True)
        self.assertEqual(
            active_overrides(env),
            [
                ("BASALT_BM3_ZHA", "/models/bm3.zhar"),
                ("BASALT_CUSTOM_SECRET", REDACTED_VALUE),
                ("BASALT_QSA_DEC_TC", "1"),
                ("BASALT_VISION_CPU", "1"),
            ],
        )
        set_vision_cpu(env, False)
        self.assertNotIn("BASALT_VISION_CPU", env)
        self.assertGreaterEqual(len(KNOWN_ENGINE_ENV_KNOBS), 40)

    def test_child_env_strips_server_credentials(self):
        fake_env = {
            "PATH": os.environ.get("PATH", "/usr/bin"),
            "BASALT_API_KEY": "super-secret-api-key",
            "BASALT_API_KEY_FILE": "/run/secrets/basalt_key",
            "BASALT_EXTRA_TOKEN": "private-token",
            "BASALT_QSA_DEC_TC": "1",
            "BASALT_BM3_ZHA": "/models/bm3.zhar",
        }
        with mock.patch.dict(os.environ, fake_env, clear=False):
            cenv = child_env({"gpu": 0})
        self.assertNotIn("BASALT_API_KEY", cenv)
        self.assertNotIn("BASALT_API_KEY_FILE", cenv)
        self.assertNotIn("BASALT_EXTRA_TOKEN", cenv)
        self.assertEqual(cenv.get("BASALT_QSA_DEC_TC"), "1")
        self.assertEqual(cenv.get("BASALT_BM3_ZHA"), "/models/bm3.zhar")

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
