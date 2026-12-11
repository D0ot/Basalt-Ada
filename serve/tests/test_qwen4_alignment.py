"""Tests for Qwen4-35B-A3B reasoning/sampling alignment and two-layer OutputParser cursor state."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.api.logprobs import Channels
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser, ParserCursor, openai_to_messages
from serve.models import dialect_for
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer


class Qwen4AlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        tpl_path = Path(__file__).resolve().parents[1] / "chat_template.jinja"
        self.tpl = ChatTemplate.from_file(tpl_path)
        self.dialect = Qwen()
        self.tok = ByteTokenizer()

    def test_distinct_reasoning_effort_levels(self) -> None:
        msgs = [{"role": "user", "content": "Solve x^2 = 4"}]
        svc = Service(MockEngine(self.tok, "</think>ok"), self.tok, self.tpl, model_name="qwen4", dialect=self.dialect)

        def render(**req):
            m, tools, kw = openai_to_messages({"messages": msgs, **req})
            return svc.render_prompt(m, tools, kw)

        p_default = render()
        p_xhigh = render(reasoning_effort="xhigh")
        p_max = render(reasoning_effort="max")
        p_high = render(reasoning_effort="high")
        p_med = render(reasoning_effort="medium")
        p_low = render(reasoning_effort="low")
        p_off = render(reasoning_effort="off")

        self.assertEqual(p_default, p_xhigh)
        self.assertEqual(p_xhigh, p_max)
        self.assertIn("Reasoning effort is set to xhigh.", p_xhigh)
        self.assertIn("Reasoning effort is set to high.", p_high)
        self.assertNotEqual(p_high, p_xhigh)
        self.assertNotIn("Reasoning effort is set to", p_med)
        self.assertIn("Reasoning effort is set to low.", p_low)
        self.assertTrue(p_off.endswith("<think>\n\n</think>\n\n"))

    def test_mode_aware_qwen4_sampling_isolation_and_cli_override(self) -> None:
        seen_sampling: list[dict] = []

        class RecordingEngine(MockEngine):
            def generate(self, prompt, max_new, sampling=None, cancel=None, **kw):
                seen_sampling.append(dict(sampling or {}))
                return super().generate(prompt, max_new, sampling=sampling, cancel=cancel, **kw)

        cfg = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        eng = RecordingEngine(
            self.tok,
            ["thinking</think>\n\nanswer", "direct answer", "override answer", "cli-1.0", "cli-0.6", "qwen35-ans"],
        )
        svc = Service(
            eng, self.tok, self.tpl, model_name="qwen4", dialect=dialect_for("qwen4exp"), sampling_defaults=cfg
        )

        # 1. Thinking mode uses Thinking defaults (temp=1.0, top_p=0.95, top_k=20)
        list(svc.run([1, 2], True, None, 32, {}, threading.Event()))
        self.assertEqual(seen_sampling[-1]["temperature"], 1.0)
        self.assertEqual(seen_sampling[-1]["top_p"], 0.95)
        self.assertEqual(seen_sampling[-1]["top_k"], 20)

        # 2. Non-thinking mode on qwen4exp pivots unrequested defaults to official Non-thinking parameters
        list(svc.run([1, 2], False, None, 32, {}, threading.Event()))
        self.assertEqual(seen_sampling[-1]["temperature"], 0.7)
        self.assertEqual(seen_sampling[-1]["top_p"], 0.80)
        self.assertEqual(seen_sampling[-1]["top_k"], 20)
        self.assertEqual(seen_sampling[-1]["presence_penalty"], 1.5)

        # 3. Client-explicit sampling fields always override mode defaults
        list(svc.run([1, 2], False, None, 32, {"temperature": 0.15}, threading.Event()))
        self.assertEqual(seen_sampling[-1]["temperature"], 0.15)
        self.assertEqual(seen_sampling[-1]["top_p"], 0.80)

        # 4. Explicit CLI --temperature (recorded in svc.sampling_cli) is never overwritten on non-thinking requests
        svc.sampling_cli = {"temperature"}
        list(svc.run([1, 2], False, None, 32, {}, threading.Event()))
        self.assertEqual(seen_sampling[-1]["temperature"], 1.0)

        svc_cli06 = Service(
            eng,
            self.tok,
            self.tpl,
            model_name="qwen4",
            dialect=dialect_for("qwen4exp"),
            sampling_defaults={"temperature": 0.6, "top_p": 0.95, "top_k": 20},
        )
        svc_cli06.sampling_cli = {"temperature"}
        list(svc_cli06.run([1, 2], False, None, 32, {}, threading.Event()))
        self.assertEqual(seen_sampling[-1]["temperature"], 0.6)
        self.assertEqual(seen_sampling[-1]["top_p"], 0.95)
        self.assertNotIn("presence_penalty", seen_sampling[-1])

        # 5. Non-qwen4exp architectures (qwen35, qwen35moe, None) never inject Qwen4 non-thinking sampling
        for other_arch in ("qwen35", "qwen35moe", None):
            d = dialect_for(other_arch)
            self.assertEqual(d.adapt_mode_sampling(cfg, thinking=False, explicit_keys=set()), cfg, other_arch)
        svc_q35 = Service(
            eng, self.tok, self.tpl, model_name="qwen35", dialect=dialect_for("qwen35"), sampling_defaults=cfg
        )
        list(svc_q35.run([1, 2], False, None, 32, {}, threading.Event()))
        self.assertEqual(seen_sampling[-1], cfg)

    def test_two_layer_parser_cursor_and_logprobs_channels(self) -> None:
        tools = [{"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        parser = OutputParser(thinking=True, tools=tools, stream_tools=False)
        ch = Channels(thinking=True)
        self.assertEqual(parser.cursor, ParserCursor(think_scope=True, mode="thinking"))

        pieces = [
            "Need lookup first.\n",
            "<tool_call>\n<function=lookup>\n<parameter=q>\nada\n</parameter>\n</function>\n</tool_call>",
            "\nstill thinking before close</think>\n\n",
            "Final answer.",
        ]
        routed: list[tuple[str, str]] = []
        all_events = []
        for piece in pieces:
            c0, c1, evs = parser.feed_cursor(piece)
            all_events.extend(evs)
            ent = {"token": piece, "logprob": -0.1, "bytes": [], "top_logprobs": []}
            for chan, item, _ in ch.token_cursor(ent, c0, c1, evs):
                routed.append((chan, item["token"]))
        tail_evs = parser.finish()
        all_events.extend(tail_evs)
        for chan, item, _ in ch.finish(tail_evs):
            routed.append((chan, item["token"]))

        self.assertEqual(parser.cursor, ParserCursor(think_scope=False, mode="text"))
        self.assertTrue(any(e.kind == "tool_call" and e.call.name == "lookup" for e in all_events))
        self.assertTrue(any(e.kind == "reasoning" and "still thinking before close" in (e.text or "") for e in all_events))
        self.assertTrue(any(e.kind == "content" and "Final answer." in (e.text or "") for e in all_events))
        self.assertIn(("reasoning", "Need lookup first.\n"), routed)
        self.assertIn(("content", "Final answer."), routed)


if __name__ == "__main__":
    unittest.main()
