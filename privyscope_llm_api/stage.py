"""The ``privyscope.stages`` refinement stage for online LLM APIs."""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .config import LLMAPIConfig
from .scorer import NONE, ChoiceMenu, ScoringError, binary_prompt, choice_probs, p_yes
from .types import Span

log = logging.getLogger(__name__)


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    skipped_over_cap: int = 0


def masked_context(text: str, span: Span, others: Sequence[Span], chars: int, mask: bool) -> str:
    """Text around ``span``; other detected spans become ``<LABEL>`` so they are not sent."""
    lo, hi = max(0, span.start - chars), min(len(text), span.end + chars)
    if not mask:
        return text[lo:hi]
    out, pos = [], lo
    for o in sorted(others, key=lambda s: s.start):
        if o.end <= lo or o.start >= hi or o == span:
            continue
        if o.start > pos:
            out.append(text[pos:o.start])
        out.append(f"<{o.label}>")
        pos = max(pos, min(o.end, hi))
    out.append(text[pos:hi])
    return "".join(out)


class LLMAPIStage:
    """Verify detections with an online LLM: drop spans the model says are wrong.

    Only spans the model stage found are sent by default, each with a short context in which every
    other detected span is masked. A provider error on one candidate keeps that span.
    """

    def __init__(self, config: LLMAPIConfig, provider=None) -> None:
        if not config.consent:
            raise ValueError(
                "llm-api sends candidate text to a third-party API. Set `consent: true` in the "
                "stage config to confirm that is acceptable for your data."
            )
        self.config = config
        self.provider = provider or config.make_provider()
        self.menu = ChoiceMenu(config.labels) if config.judge == "choice" else None
        self.usage = Usage()
        self._cache: "OrderedDict[str, object]" = OrderedDict()
        self._lock = threading.Lock()

    # -- cache + accounting -------------------------------------------------
    def _lookup(self, prompt: str):
        with self._lock:
            if prompt in self._cache:
                self._cache.move_to_end(prompt)
                self.usage.cache_hits += 1
                return self._cache[prompt]
        return None

    def _store(self, prompt: str, value) -> None:
        with self._lock:
            self._cache[prompt] = value
            while len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)

    def _ask(self, prompts: List[str]):
        """Verdicts for ``prompts`` (cache first); an unreadable answer is ``None``."""
        results: List[Optional[object]] = [self._lookup(p) for p in prompts]
        todo = [i for i, r in enumerate(results) if r is None]
        unique = list(dict.fromkeys(prompts[i] for i in todo))
        answers = self.provider.ask_many(unique) if unique else []
        by_prompt = {}
        for prompt, ans in zip(unique, answers):
            with self._lock:
                self.usage.calls += 1
                self.usage.prompt_tokens += ans.prompt_tokens
                self.usage.completion_tokens += ans.completion_tokens
            try:
                value = p_yes(ans) if self.menu is None else choice_probs(ans, self.menu)
            except ScoringError as exc:
                log.warning("llm-api: %s; the span is kept", exc)
                continue
            by_prompt[prompt] = value
            self._store(prompt, value)
        return [results[i] if results[i] is not None else by_prompt.get(prompts[i]) for i in range(len(prompts))]

    # -- the stage ----------------------------------------------------------
    def refine(self, text: str, spans: Sequence[Span], regex_spans: Sequence[Span] = ()) -> List[Span]:
        cfg = self.config
        spans = list(spans)
        trusted = set(regex_spans) if cfg.skip_verified else set()
        eligible = [s for s in spans if s not in trusted and s.label in cfg.labels]
        self.usage.skipped_over_cap += max(0, len(eligible) - cfg.max_candidates)
        checked = eligible[: cfg.max_candidates]

        prompts = []
        for s in checked:
            ctx = masked_context(text, s, spans, cfg.context_chars, cfg.mask_context)
            cand = text[s.start:s.end]
            prompts.append(
                binary_prompt(s.label, cfg.labels[s.label], ctx, cand)
                if self.menu is None else self.menu.prompt(ctx, cand)
            )
        verdicts = self._ask(prompts)

        replace = {}
        for s, v in zip(checked, verdicts):
            if v is None:
                continue
            if self.menu is None:
                if 1.0 - v >= cfg.none_threshold:
                    replace[s] = None
            elif v[NONE] >= cfg.none_threshold:
                replace[s] = None
            else:
                best = max((k for k in v if k != NONE), key=v.get)
                replace[s] = Span(best, s.start, s.end)
        return [r for r in (replace.get(s, s) for s in spans) if r is not None]


class _DefaultStage:
    """Entry-point object: inert until configured, consented to, and a key is stored."""

    def __init__(self) -> None:
        self._inner: Optional[LLMAPIStage] = None
        self._resolved = False

    def refine(self, text, spans, regex_spans=()):
        if not self._resolved:
            self._resolved = True
            try:
                cfg = LLMAPIConfig.from_env()
                self._inner = LLMAPIStage(cfg) if cfg.configured else None
            except Exception as exc:  # noqa: BLE001 - bad config/key/consent: stay off, say why once
                log.error("llm-api is disabled: %s", exc)
        return list(spans) if self._inner is None else self._inner.refine(text, spans, regex_spans)


default_stage = _DefaultStage()
