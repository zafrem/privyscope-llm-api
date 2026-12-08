"""Shared HTTP plumbing. Stdlib only; the API key lives only in a request header."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


class ProviderError(RuntimeError):
    """An API failure. The message never contains the API key."""


@dataclass
class Answer:
    text: str                                   # what the model replied
    logprobs: Optional[Dict[str, float]] = None  # first-token {token: logprob}, when the API gives them
    prompt_tokens: int = 0
    completion_tokens: int = 0


class HTTPProvider:
    """Subclasses build the request and parse the reply; this class sends it."""

    name = ""
    optional_fields = ("temperature", "logprobs")  # retried without, if a 400 names one

    def __init__(self, config, api_key: str) -> None:
        if not api_key:
            raise ProviderError("empty API key")
        self.cfg = config
        self._key = api_key
        self.timeout = config.timeout
        self.concurrency = max(1, config.concurrency)
        self._rejected: frozenset = frozenset()  # what this model refused; not sent again

    # -- subclass hooks -----------------------------------------------------
    def url(self) -> str:
        raise NotImplementedError

    def headers(self) -> Dict[str, str]:
        raise NotImplementedError

    def body(self, prompt: str, drop: frozenset) -> dict:
        raise NotImplementedError

    def parse(self, data: dict) -> Answer:
        raise NotImplementedError

    # -- sending ------------------------------------------------------------
    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***")[:300]

    def _post(self, prompt: str, drop: frozenset) -> dict:
        req = urllib.request.Request(
            self.url(),
            data=json.dumps(self.body(prompt, drop)).encode("utf-8"),
            headers={"Content-Type": "application/json", **self.headers()},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            return json.load(resp)

    def ask(self, prompt: str) -> Answer:
        """One prompt, one short answer. A 400 that names an optional field retries without it."""
        drop = self._rejected
        for _attempt in range(len(self.optional_fields) + 1):
            try:
                return self.parse(self._post(prompt, drop))
            except urllib.error.HTTPError as exc:
                detail = self._scrub(exc.read().decode("utf-8", "replace"))
                optional = {f for f in self.optional_fields if f in detail.lower()} - drop
                if "thinking" in optional:
                    optional.discard("effort")  # such messages mention effort levels; effort itself is fine
                if exc.code == 400 and optional:
                    drop = drop | optional
                    self._rejected = self._rejected | optional
                    continue
                raise ProviderError(f"{self.name} HTTP {exc.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
                raise ProviderError(f"{self.name} request failed: {self._scrub(str(exc))}") from None
        raise ProviderError(f"{self.name}: request rejected after dropping optional fields")

    def ask_many(self, prompts: Sequence[str]) -> List[Answer]:
        if len(prompts) <= 1 or self.concurrency == 1:
            return [self.ask(p) for p in prompts]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(self.ask, prompts))
