"""OpenAI Chat Completions (also OpenAI-compatible gateways via ``base_url``)."""
from __future__ import annotations

from typing import Dict

from .base import Answer, HTTPProvider


class OpenAIProvider(HTTPProvider):
    name = "openai"

    def url(self) -> str:
        return (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"

    def headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"}

    def body(self, prompt: str, drop: frozenset) -> dict:
        body = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": self.cfg.max_output_tokens,
        }
        if self.cfg.temperature is not None and "temperature" not in drop:
            body["temperature"] = self.cfg.temperature
        if self.cfg.logprobs and "logprobs" not in drop:
            body.update(logprobs=True, top_logprobs=20)
        return body

    def parse(self, data: dict) -> Answer:
        choice = data["choices"][0]
        lp = None
        content = (choice.get("logprobs") or {}).get("content") or []
        if content:
            lp = {t["token"]: t["logprob"] for t in content[0].get("top_logprobs", [])}
        usage = data.get("usage") or {}
        return Answer(choice["message"].get("content") or "", lp,
                      usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
