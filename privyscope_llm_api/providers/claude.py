"""Anthropic Messages API. Claude returns no token probabilities, so answers are hard Y/N."""
from __future__ import annotations

from typing import Dict

from .base import Answer, HTTPProvider


# Output budget when a model refuses to turn thinking off: the reply is still one letter, but the
# tokens it may spend thinking first count against max_tokens.
THINKING_MAX_TOKENS = 1024


class ClaudeProvider(HTTPProvider):
    name = "claude"
    optional_fields = ("temperature", "thinking", "effort")

    def url(self) -> str:
        return (self.cfg.base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"

    def headers(self) -> Dict[str, str]:
        return {"x-api-key": self._key, "anthropic-version": "2023-06-01"}

    def body(self, prompt: str, drop: frozenset) -> dict:
        body = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Several current models think by default; with a few output tokens that returns no answer at all.
        if "thinking" not in drop:
            body["thinking"] = {"type": "disabled"}
        else:  # this model cannot turn it off: keep it short and leave room for the answer
            body["max_tokens"] = max(self.cfg.max_output_tokens, THINKING_MAX_TOKENS)
            if "effort" not in drop:
                body["output_config"] = {"effort": "low"}
        if self.cfg.temperature is not None and "temperature" not in drop:
            body["temperature"] = self.cfg.temperature
        return body

    def parse(self, data: dict) -> Answer:
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return Answer(text, None, usage.get("input_tokens", 0), usage.get("output_tokens", 0))
