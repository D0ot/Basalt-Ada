"""A `<tool_call>` the model writes inside its thinking is a call.

The turn's format puts the calls at the end of the turn and a thinking model may write one before closing it. The
call ends the thinking, so the reply needs no second pass to close it (a pass that injects `</think>` and lets the
model write the call again: the agent then saw the call as thinking text and made the call twice).
"""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import CALL_END, CALL_START, ChatTemplate, OutputParser
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
CALL = f"{CALL_START}\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n{CALL_END}"
WIDTHS = (1, 2, 3, 7, 100_000)


def parse(text, width, stream_tools=True):
    p = OutputParser(thinking=True, tools=TOOLS, stream_tools=stream_tools)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


def calls(evs):
    return [e.call for e in evs if e.kind == "tool_call"]


class CallInsideTheThinking(unittest.TestCase):
    def test_the_call_is_a_call_and_ends_the_thinking(self):
        text = "let me look\n" + CALL
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(stream_tools=stream_tools, width=width):
                    p, evs = parse(text, width, stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "let me look\n")
                    self.assertEqual(joined(evs, "content"), "")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])
                    self.assertEqual(calls(evs)[0].arguments, {"command": "ls -la"})
                    self.assertEqual(p.state, "content")

    def test_the_thinking_after_the_call_is_thinking(self):
        # the model goes on thinking after its call: up to its </think> that is reasoning, and the tag is not the answer's
        text = "plan\n" + CALL + "\nmore\n</think>\n\nanswer"
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(stream_tools=stream_tools, width=width):
                    _, evs = parse(text, width, stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "plan\nmore\n")
                    self.assertEqual(joined(evs, "content"), "answer")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])

    def test_two_calls_written_inside_the_thinking(self):
        text = "plan\n" + CALL + "\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.arguments["command"] for c in calls(evs)], ["ls -la", "ls -la"])
                self.assertEqual(joined(evs, "reasoning"), "plan\n")

    def test_a_quoted_call_in_a_fence_stays_thinking(self):
        text = ("the format is:\n\n```\n" + CALL + "\n```\n\nthat is how I call it\n</think>\n\n" + CALL)
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])     # only the real one
                self.assertIn(CALL_START, joined(evs, "reasoning"))
                self.assertEqual(joined(evs, "reasoning"), text[:text.index("</think>")])

    def test_a_quoted_call_in_an_inline_span_stays_thinking(self):
        text = "a call starts with `<tool_call>` and a name\n</think>\n\nanswer"
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), "a call starts with `<tool_call>` and a name\n")

    def test_an_opener_split_across_tokens_is_not_thinking_text(self):
        p, evs = parse("plan\n<tool_cl", 1)
        self.assertEqual(joined(evs, "reasoning"), "plan\n<tool_cl")       # unfinished: the text it is
        self.assertEqual(calls(evs), [])

    def test_a_call_after_the_thinking_is_unchanged(self):
        text = "plan\n</think>\n\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(joined(evs, "reasoning"), "plan\n")
                self.assertEqual([c.name for c in calls(evs)], ["bash"])

    def test_a_mid_line_mention_stays_thinking(self):
        # the shape a run against a code-reading task produces: the thinking writes about the tag, mid-sentence
        thought = ("the template reads a `<tool_call>` before its own `</think>`; a call in the middle of"
                   " a sentence is the text it writes about")
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(thought + "\n</think>\n\nanswer", width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), thought + "\n")
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_line_start_mention_without_a_name_stays_thinking(self):
        # a line of its own, but no `\n<function=` behind it: still what the thinking writes about
        text = "plan\n<tool_call> is how the turn ends\n</think>\n\nanswer"
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), "plan\n<tool_call> is how the turn ends\n")
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_mention_then_the_real_call_at_a_line_start(self):
        text = "I will use <tool_call> here\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])
                self.assertEqual(joined(evs, "reasoning"), "I will use <tool_call> here\n")

    def test_missing_close_tag_inside_thinking_preserves_answer_and_subsequent_calls(self):
        # 1) Inline call inside <think> omits </tool_call>, followed by </think> and the final answer.
        text1 = (
            f"Let me check.\n{CALL_START}\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
            "</think>\n\nThe answer is 42."
        )
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(case="answer", stream_tools=stream_tools, width=width):
                    p, evs = parse(text1, width, stream_tools=stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "Let me check.\n")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])
                    self.assertEqual(calls(evs)[0].arguments, {"command": "ls"})
                    self.assertEqual(joined(evs, "content"), "The answer is 42.")
                    self.assertFalse(p.think_open)

        # 2) Two </tool_call>-less inline calls inside <think> must remain distinct without merging parameters.
        tools2 = [
            {"name": "a", "parameters": {"properties": {"x": {"type": "integer"}}}},
            {"name": "b", "parameters": {"properties": {"y": {"type": "integer"}}}},
        ]
        text2 = (
            f"plan\n{CALL_START}\n<function=a>\n<parameter=x>1</parameter>\n</function>\n"
            f"{CALL_START}\n<function=b>\n<parameter=y>2</parameter>\n</function>"
        )
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(case="two_calls", stream_tools=stream_tools, width=width):
                    p = OutputParser(thinking=True, tools=tools2, stream_tools=stream_tools)
                    evs = []
                    for i in range(0, len(text2), width):
                        evs += p.feed(text2[i:i + width])
                    evs += p.finish()
                    cs = calls(evs)
                    self.assertEqual([(c.name, c.arguments) for c in cs], [("a", {"x": 1}), ("b", {"y": 2})])
                    self.assertEqual(joined(evs, "reasoning"), "plan\n")


class ReplyThatEndsInItsCall(unittest.TestCase):
    """The reply the log captured: thinking, its call, the turn's end. One pass, one call, no second generation."""

    def run_reply(self, script):
        tok = ByteTokenizer()
        engine = MockEngine(tok, script, max_context=4096)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = 0                            # no thinking budget: its wrap is a pass of its own
        evs = [x for kind, x in svc.run(tok.encode("hi"), True, TOOLS, 400, {}, threading.Event()) if kind == "event"]
        return engine, evs

    def test_the_call_does_not_come_back_as_a_second_call(self):
        engine, evs = self.run_reply("let me look\n" + CALL)
        self.assertEqual([c.name for c in calls(evs)], ["bash"])
        self.assertEqual(joined(evs, "reasoning"), "let me look\n")
        self.assertNotIn(CALL_START, joined(evs, "reasoning"))
        self.assertEqual(len(engine.requests), 1)      # the turn ended in the call: no pass closed the thinking

    def test_a_thinking_only_turn_is_still_closed_by_the_server(self):
        engine, evs = self.run_reply("let me think about it\n")
        self.assertEqual(len(engine.requests), 2)      # ended while thinking: the server closes it and goes on
        self.assertEqual(calls(evs), [])

    def test_tool_free_request_keeps_call_markup_inside_thinking(self):
        text = "example:\n" + CALL + "\n</think>\n\ndone"
        for stream_tools in (False, True):
            p = OutputParser(thinking=True, tools=None, stream_tools=stream_tools)
            evs = p.feed(text) + p.finish()
            self.assertEqual(calls(evs), [])
            self.assertIn(CALL_START, joined(evs, "reasoning"))
            self.assertEqual(joined(evs, "content"), "done")

    def test_malformed_or_truncated_inline_call_emits_zero_orphan_tool_start_and_stays_reasoning(self):
        bad_closed = f"plan\n{CALL_START}\n<function=bash>\n<parameter=command>\nls\n{CALL_END}\nmore\n</think>\n\nok"
        for stream_tools in (False, True):
            for width in WIDTHS:
                p, evs = parse(bad_closed, width, stream_tools=stream_tools)
                self.assertEqual([e.kind for e in evs if e.kind.startswith("tool")], [])
                self.assertIn(CALL_START, joined(evs, "reasoning"))
                self.assertEqual(joined(evs, "content"), "ok")
        truncated = f"plan\n{CALL_START}\n<function=bash>\n<parameter=command>\nls"
        for stream_tools in (False, True):
            p, evs = parse(truncated, 3, stream_tools=stream_tools)
            self.assertEqual([e.kind for e in evs if e.kind.startswith("tool")], [])
            self.assertEqual(joined(evs, "content"), "")
            self.assertIn(CALL_START, joined(evs, "reasoning"))

    def test_post_call_thinking_loop_stops_cleanly_without_duplicating_call(self):
        tok = ByteTokenizer()
        loop_tail = "\n" + ("x" * 80)
        engine = MockEngine(tok, "let me look\n" + CALL + loop_tail, max_context=4096)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = 0
        svc.thinking_loop_tokens = 32
        evs = [x for kind, x in svc.run(tok.encode("hi"), True, TOOLS, 400, {}, threading.Event()) if kind == "event"]
        self.assertEqual([c.name for c in calls(evs)], ["bash"])
        self.assertEqual(len(engine.requests), 1)

    def test_soft_stop_grace_window_after_long_thinking_keeps_prefix_and_single_token_reason(self):
        import contextlib, io
        tok = ByteTokenizer()

        class SoftWindowMockEngine(MockEngine):
            def __init__(self, tok, pass1_text, pass2_text="final answer"):
                super().__init__(tok, pass1_text, max_context=4096)
                self._p1 = tok.encode(pass1_text)
                self._p2 = tok.encode(pass2_text)

            def generate(self, prompt_ids, max_new, sampling, cancel, stop_soon=None, session=None):
                self.requests.append(list(prompt_ids))
                seq = self._p1 if len(self.requests) == 1 else self._p2
                soft_seen_at = None
                for idx, tid in enumerate(seq[:max_new]):
                    if cancel.is_set():
                        return
                    yield tid
                    if stop_soon is not None and stop_soon.is_set():
                        if soft_seen_at is None:
                            soft_seen_at = idx
                        elif idx >= soft_seen_at + 5:   # simulates 5-token active verification window drain
                            return

        long_prefix = "".join(f"step {i} ok; " for i in range(35))
        pass1 = long_prefix + ("x" * 34) + "yz!.."
        eng1 = SoftWindowMockEngine(tok, pass1, "clean wrapped answer")
        svc1 = Service(eng1, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc1.answer_room = 0
        svc1.thinking_loop_tokens = 32
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evs1 = [x for kind, x in svc1.run(tok.encode("hi"), True, None, 900, {}, threading.Event()) if kind == "event"]
        self.assertEqual(len(eng1.requests), 2)
        self.assertIn("yz!", joined(evs1, "reasoning"))
        self.assertEqual(joined(evs1, "content"), "clean wrapped answer")
        self.assertIn("thinking repeated one token 34 times", buf.getvalue())

        eng2 = SoftWindowMockEngine(tok, long_prefix + "\n" + CALL + "\n" + ("q" * 34) + "uv!..")
        svc2 = Service(eng2, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc2.answer_room = 0
        svc2.thinking_loop_tokens = 32
        evs2 = [x for kind, x in svc2.run(tok.encode("hi"), True, TOOLS, 900, {}, threading.Event()) if kind == "event"]
        self.assertEqual(len(eng2.requests), 1)
        self.assertEqual([c.name for c in calls(evs2)], ["bash"])
        self.assertIn("uv!", joined(evs2, "reasoning"))

    def test_concurrent_entry_locks_distinct_slots(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, ["hello"])
        eng.batch = 2
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        st1 = {"phase": "prefill", "model": "m"}
        st2 = {"phase": "prefill", "model": "m"}
        with svc.status_lock:
            svc.live_reqs[id(st1)] = (st1, [])
            s1 = svc._slot_of(st1)
            svc.live_reqs[id(st2)] = (st2, [])
            s2 = svc._slot_of(st2)
        self.assertEqual(s1, 0)
        self.assertEqual(s2, 1)
        self.assertEqual(st1["slot"], 0)
        self.assertEqual(st2["slot"], 1)

    def test_slot_of_tracks_engine_physical_slot_across_telemetry_poll(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, ["hello"])
        eng.batch = 2
        claimed = {}
        eng.slot_of_thread = lambda tid: claimed.get(tid)
        eng.slot_view = lambda: [
            {"owner": next((t for t, s in claimed.items() if s == b), None), "held": 0}
            for b in range(2)
        ]
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        st_a = {"busy": True, "started": 1.0, "thread": 101}
        st_b = {"busy": True, "started": 2.0, "thread": 102}
        with svc.status_lock:
            svc.live_reqs[id(st_a)] = (st_a, [])
            svc._slot_of(st_a)
            svc.live_reqs[id(st_b)] = (st_b, [])
            svc._slot_of(st_b)
        claimed[101] = 1  # physical slot 1 (s2) claimed by A while B is still tokenizing
        svc.slot_table()  # background telemetry poll
        self.assertEqual(st_a["slot"], 1)
        self.assertIsNone(st_b["slot"])
        claimed[102] = 0  # B claims physical slot 0 (s1)
        with svc.status_lock:
            sa = svc._slot_of(st_a)
            svc.live_reqs.pop(id(st_a))
            sb = svc._slot_of(st_b)
            svc.live_reqs.pop(id(st_b))
        self.assertEqual((sa, sb), (1, 0))

    def test_clear_thread_slot_cleans_up_after_request_completion(self):
        import threading
        from serve.engine.process import ProcessEngine

        eng = ProcessEngine.__new__(ProcessEngine)
        eng.batch = 2
        eng.slot_cv = threading.Condition()
        eng.slot_thread = [None, None]
        eng.slot_owner = {}
        eng.thread_slot = {}
        tid = threading.get_ident()
        with eng.slot_cv:
            eng.claim_slot(1, "sess")
        self.assertEqual(eng.slot_of_thread(tid), 1)
        eng.clear_thread_slot(tid)
        self.assertIsNone(eng.slot_of_thread(tid))
        self.assertNotIn(tid, eng.thread_slot)

        tok = ByteTokenizer()
        mock_eng = MockEngine(tok, "ok")
        mock_eng.batch = 2
        cleared = []
        mock_eng.slot_of_thread = lambda t: 0
        mock_eng.clear_thread_slot = lambda t: cleared.append(t)
        svc = Service(mock_eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        list(svc.run(tok.encode("hi"), False, None, 4, {}, threading.Event()))
        self.assertEqual(cleared, [threading.get_ident()])


if __name__ == "__main__":
    unittest.main()
