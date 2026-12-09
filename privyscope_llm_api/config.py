from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Dict, Optional

PROVIDERS = ("openai", "gemini", "claude")

DEFAULT_LABELS: Dict[str, str] = {
    "PER": "person name",
    "PHONE": "phone number",
    "ID_NUM": "national or government ID number",
    "EMAIL": "email address",
    "LOC": "place or address, such as a country, city, district or street",
    "BANK": "bank account or card number",
    "DATE": "private date (e.g. birth date)",
    "SECRET": "password, API key or credential",
}

# Names that would put a secret in a config file or environment. Refused, not ignored.
_SECRET_KEYS = {"api_key", "apikey", "token", "secret", "password", "key"}


@dataclass
class LLMAPIConfig:
    provider: str = ""                  # "openai" | "gemini" | "claude"; empty -> stage is a no-op
    model: str = ""                     # model id exactly as the provider names it
    key_name: str = ""                  # name in the encrypted vault; default = provider
    consent: bool = False               # must be true: candidate text is sent to a third party
    base_url: Optional[str] = None      # OpenAI-compatible gateway, proxy or regional endpoint
    judge: str = "binary"               # "binary" Y/N per candidate (fewest tokens) | "choice" label letter
    none_threshold: float = 0.5         # drop a span when P(wrong) >= this
    skip_verified: bool = True          # regex spans are not sent (fewer calls)
    mask_context: bool = True           # other detected spans appear as <LABEL> in the context sent
    context_chars: int = 80             # context kept each side of a candidate
    max_candidates: int = 32            # calls per text; the rest pass through unchecked
    max_output_tokens: int = 4
    temperature: Optional[float] = 0.0  # dropped automatically if the model rejects it
    logprobs: bool = True               # use token probabilities when the API offers them
    cache_size: int = 2048              # identical (context, candidate, label) asks are answered once
    timeout: float = 30.0
    concurrency: int = 4
    labels: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LABELS))

    def __post_init__(self) -> None:
        if self.provider and self.provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}, got {self.provider!r}")
        if self.judge not in ("binary", "choice"):
            raise ValueError(f"judge must be 'binary' or 'choice', got {self.judge!r}")
        if not self.key_name:
            self.key_name = self.provider

    @property
    def configured(self) -> bool:
        return bool(self.provider and self.model)

    @classmethod
    def from_yaml(cls, path: str) -> "LLMAPIConfig":
        import yaml

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        leaked = sorted(k for k in data if str(k).lower() in _SECRET_KEYS)
        if leaked:
            raise ValueError(
                f"{path}: {leaked} would store a secret in plain text. Remove it and store the key "
                "encrypted instead: python -m privyscope_llm_api key set <name>"
            )
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_env(cls) -> "LLMAPIConfig":
        """``PRIVYSCOPE_LLM_API_CONFIG`` (YAML path). Unset -> an unconfigured, inert config."""
        path = os.environ.get("PRIVYSCOPE_LLM_API_CONFIG")
        return cls.from_yaml(path) if path else cls()

    def make_provider(self, api_key: Optional[str] = None):
        """Build the provider; the key comes from the encrypted vault unless passed in."""
        from .providers import make_provider
        from .secrets import get_key

        return make_provider(self, api_key if api_key is not None else get_key(self.key_name))
