"""The Qwen dialect, every Qwen model's (the MoE Flash-Next and the dense hybrids): the model's Jinja chat template and
`<tool_call><function=...>` calls."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class Qwen(Dialect):
    name = "qwen"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"
    video_pad = "<|video_pad|>"
    video_marker = "<|vision_start|><|video_pad|><|vision_end|>"
    # chat_template.jinja: tools and several calls per turn, distinct efforts xhigh/high/medium/low, a leading system turn,
    # and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def __init__(self, arch: str | None = "qwen4exp") -> None:
        self.arch = arch

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        # Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t seconds>", then the
        # group's pads between its own start and end
        return "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")

    # Official Qwen4-35B-A3B mode-specific sampling defaults:
    #   Thinking mode:     temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
    #   Non-thinking mode: temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5
    THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
    NON_THINKING_SAMPLING = {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high, xhigh or max")
        return "xhigh" if level == "max" else level

    def adapt_mode_sampling(self, configured: dict, *, thinking: bool,
                            explicit_keys: set[str], use_official_when_empty: bool = False) -> dict:
        if self.arch != "qwen4exp":
            return dict(configured or {})
        out = dict(configured or {})
        target = self.THINKING_SAMPLING if thinking else self.NON_THINKING_SAMPLING
        if not out:
            if not use_official_when_empty:
                return out
            return {k: v for k, v in target.items() if k not in explicit_keys}
        if not thinking:
            # When server config carries Qwen4 thinking-mode defaults (temp=1.0 / top_p=0.95) and a request
            # disables thinking without overriding sampling, pivot unrequested keys to Non-thinking defaults.
            if out.get("temperature") == 1.0 and out.get("top_p") in (0.95, None):
                for k, v in self.NON_THINKING_SAMPLING.items():
                    if k not in explicit_keys:
                        if k not in out or out.get(k) == self.THINKING_SAMPLING.get(k):
                            out[k] = v
        return out
