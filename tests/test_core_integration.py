"""The stage runs inside the real core engine (needs the core with the ``privyscope.stages`` hook)."""
from pathlib import Path

import pytest

privyscope = pytest.importorskip("privyscope")
from privyscope._api import Privyscope  # noqa: E402
from privyscope._core.regex_filter import RegexFilter  # noqa: E402

from privyscope_llm_api import LLMAPIConfig, LLMAPIStage  # noqa: E402
from privyscope_llm_api.providers.base import Answer  # noqa: E402

RULES = Path(privyscope.__file__).resolve().parents[1] / "tests" / "fixtures" / "regex_rules.min.yaml"


class Always:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def ask_many(self, prompts):
        self.prompts += list(prompts)
        return [Answer(self.reply, None, 20, 1) for _ in prompts]


def engine(stage):
    return Privyscope(RegexFilter.from_yaml(RULES), stages=[stage])


def test_regex_spans_are_trusted_by_default():
    prov = Always("N")
    stage = LLMAPIStage(LLMAPIConfig(provider="claude", model="m", consent=True), prov)
    assert engine(stage).redact("mail a@b.com now").detected_spans
    assert prov.prompts == []                       # nothing sent for a regex hit


def test_llm_can_veto_when_not_skipping_verified():
    stage = LLMAPIStage(LLMAPIConfig(provider="claude", model="m", consent=True, skip_verified=False),
                        Always("N"))
    assert engine(stage).redact("mail a@b.com now").detected_spans == []
