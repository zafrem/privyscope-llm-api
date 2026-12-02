"""Lean prompts and answer reading. Short prompts and one-token answers keep the bill small.

Fixed instruction text comes first so providers that cache prompt prefixes can reuse it.
"""
from __future__ import annotations

import math
import string
from typing import Dict, List, Mapping, Optional

from .providers.base import Answer

NONE = "NONE"


class ScoringError(RuntimeError):
    pass


def binary_prompt(label: str, description: str, context: str, candidate: str) -> str:
    return (
        "PII check: is the candidate really the stated category in this text? Reply Y or N.\n"
        f"Category: {label} ({description})\nText: {context}\nCandidate: {candidate}"
    )


class ChoiceMenu:
    """One letter per label plus NONE, so every option is a single token."""

    def __init__(self, labels: Mapping[str, str]) -> None:
        if len(labels) + 1 > len(string.ascii_uppercase):
            raise ValueError("too many labels for single-letter options")
        names = list(labels) + [NONE]
        self.letter_of: Dict[str, str] = dict(zip(names, string.ascii_uppercase))
        self.name_of = {v: k for k, v in self.letter_of.items()}
        menu = "\n".join(f"{self.letter_of[n]}={n} ({labels[n]})" for n in labels)
        self.prefix = (
            "PII check: which category is the candidate in this text? Reply with one letter.\n"
            f"{menu}\n{self.letter_of[NONE]}=NONE (not personal information)\n"
        )

    def prompt(self, context: str, candidate: str) -> str:
        return f"{self.prefix}Text: {context}\nCandidate: {candidate}"


def _pool(logprobs: Mapping[str, float], accept) -> Dict[str, float]:
    pooled: Dict[str, float] = {}
    for tok, lp in logprobs.items():
        key = accept(tok.strip().upper())
        if key:
            pooled[key] = pooled.get(key, 0.0) + math.exp(lp)
    return pooled


def p_yes(answer: Answer) -> float:
    """P(the proposed label is right). Exact when the API gives probabilities, else a hard 0/1."""
    if answer.logprobs:
        pooled = _pool(answer.logprobs, lambda t: "Y" if t in ("Y", "YES") else "N" if t in ("N", "NO") else None)
        if pooled:
            return pooled.get("Y", 0.0) / sum(pooled.values())
    first = answer.text.strip().upper()[:1]
    if first in ("Y", "N"):
        return 1.0 if first == "Y" else 0.0
    raise ScoringError(f"expected Y or N, got {answer.text.strip()[:20]!r}")


def choice_probs(answer: Answer, menu: ChoiceMenu) -> Dict[str, float]:
    letters = set(menu.name_of)
    pooled: Dict[str, float] = {}
    if answer.logprobs:
        pooled = _pool(answer.logprobs, lambda t: t if t in letters else None)
    if not pooled:
        first: Optional[str] = answer.text.strip().upper()[:1]
        if first not in letters:
            raise ScoringError(f"expected one option letter, got {answer.text.strip()[:20]!r}")
        pooled = {first: 1.0}
    total = sum(pooled.values())
    return {name: pooled.get(letter, 0.0) / total for name, letter in menu.letter_of.items()}
