"""Google Gemini ``generateContent``. The key goes in a header, never in the URL."""
from __future__ import annotations

from typing import Dict

from .base import Answer, HTTPProvider


class GeminiProvider(HTTPProvider):
    name = "gemini"

    def url(self) -> str:
        base = (self.cfg.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        model = self.cfg.model if self.cfg.model.startswith("models/") else f"models/{self.cfg.model}"
        return f"{base}/{model}:generateContent"

    def headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self._key}

    def body(self, prompt: str, drop: frozenset) -> dict:
        gen = {"maxOutputTokens": self.cfg.max_output_tokens}
        if self.cfg.temperature is not None and "temperature" not in drop:
            gen["temperature"] = self.cfg.temperature
        if self.cfg.logprobs and "logprobs" not in drop:
            gen.update(responseLogprobs=True, logprobs=19)
        return {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}

    def parse(self, data: dict) -> Answer:
        cand = data["candidates"][0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        lp = None
        top = (cand.get("logprobsResult") or {}).get("topCandidates") or []
        if top:
            lp = {c["token"]: c["logProbability"] for c in top[0].get("candidates", [])}
        usage = data.get("usageMetadata") or {}
        return Answer(text, lp, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))
