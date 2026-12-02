import logging

import pytest

from privyscope_llm_api import stage as stage_mod
from privyscope_llm_api.config import LLMAPIConfig
from privyscope_llm_api.providers.base import Answer
from privyscope_llm_api.stage import LLMAPIStage, masked_context
from privyscope_llm_api.types import Span

TEXT = "Contact Alice Kim at Main Street 5 or alice@x.com."
PER, LOC, MAIL = Span("PER", 8, 17), Span("LOC", 21, 34), Span("EMAIL", 38, 49)


class Fake:
    """Answers Y for candidates in ``yes``; records prompts."""

    def __init__(self, yes=(), reply=None):
        self.yes, self.reply, self.prompts = set(yes), reply, []

    def ask_many(self, prompts):
        self.prompts += list(prompts)
        out = []
        for p in prompts:
            cand = p.split("Candidate: ")[1]
            text = self.reply or ("Y" if cand in self.yes else "N")
            out.append(Answer(text, None, 30, 1))
        return out


def make(provider, **kw):
    kw.setdefault("provider", "claude")
    kw.setdefault("model", "m")
    kw.setdefault("consent", True)
    return LLMAPIStage(LLMAPIConfig(**kw), provider)


def test_consent_is_required():
    with pytest.raises(ValueError, match="consent"):
        LLMAPIStage(LLMAPIConfig(provider="claude", model="m"), Fake())


def test_binary_drops_wrong_spans_and_keeps_labels():
    st = make(Fake(yes={"Alice Kim"}))
    assert st.refine(TEXT, [PER, LOC], []) == [PER]


def test_regex_spans_are_not_sent_and_unlisted_labels_pass_through():
    prov = Fake()
    st = make(prov)
    url = Span("URL", 0, 3)
    assert st.refine(TEXT, [PER, MAIL, url], [MAIL]) == [MAIL, url]
    assert len(prov.prompts) == 1 and "alice@x.com" not in prov.prompts[0].split("Candidate:")[0]


def test_other_spans_are_masked_in_the_context_that_is_sent():
    prov = Fake(yes={"Alice Kim"})
    make(prov).refine(TEXT, [PER, LOC, MAIL], [MAIL])
    sent = prov.prompts[0]
    assert "<EMAIL>" in sent and "alice@x.com" not in sent
    assert masked_context(TEXT, PER, [PER, MAIL], 80, mask=False).endswith("alice@x.com.")


def test_cap_cache_and_usage():
    prov = Fake(yes={"Alice Kim"})
    st = make(prov, max_candidates=1)
    assert st.refine(TEXT, [PER, LOC], []) == [PER, LOC]       # LOC is over the cap: kept unchecked
    assert st.usage.skipped_over_cap == 1 and st.usage.calls == 1
    st.refine(TEXT, [PER, LOC], [])                              # same ask again: answered from cache
    assert st.usage.calls == 1 and st.usage.cache_hits == 1 and len(prov.prompts) == 1
    assert (st.usage.prompt_tokens, st.usage.completion_tokens) == (30, 1)


def test_unreadable_answer_keeps_the_span(caplog):
    st = make(Fake(reply="maybe"))
    with caplog.at_level(logging.WARNING):
        assert st.refine(TEXT, [PER], []) == [PER]
    assert "span is kept" in caplog.text


def test_logprobs_give_probabilistic_threshold():
    class P:
        def ask_many(self, prompts):
            return [Answer("Y", {"Y": -1.2, "N": -0.36})]   # P(yes) ~ 0.30
    assert make(P(), none_threshold=0.5).refine(TEXT, [PER], []) == []
    assert make(P(), none_threshold=0.8).refine(TEXT, [PER], []) == [PER]


def test_choice_mode_relabels_and_drops():
    class P:
        def ask_many(self, prompts):
            return [Answer("A"), Answer("I")]               # A=PER, I=NONE (8 labels -> NONE is 'I')
    st = make(P(), judge="choice")
    assert st.refine(TEXT, [LOC, PER], []) == [Span("PER", LOC.start, LOC.end)]


def test_default_stage_is_inert_without_config_key_or_consent(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("PRIVYSCOPE_LLM_API_CONFIG", raising=False)
    assert stage_mod._DefaultStage().refine(TEXT, [PER], []) == [PER]
    cfg = tmp_path / "c.yaml"
    cfg.write_text("provider: claude\nmodel: m\n")
    monkeypatch.setenv("PRIVYSCOPE_LLM_API_CONFIG", str(cfg))
    with caplog.at_level(logging.ERROR):
        assert stage_mod._DefaultStage().refine(TEXT, [PER], []) == [PER]
    assert "disabled" in caplog.text and "consent" in caplog.text


def test_plaintext_key_in_config_is_refused(tmp_path):
    cfg = tmp_path / "c.yaml"
    for name in ("api_key", "token", "secret"):
        cfg.write_text(f"provider: openai\nmodel: m\n{name}: sk-abc\n")
        with pytest.raises(ValueError, match="plain text"):
            LLMAPIConfig.from_yaml(str(cfg))
    cfg.write_text("provider: openai\nmodel: m\nbogus: 1\n")
    with pytest.raises(ValueError, match="unknown"):
        LLMAPIConfig.from_yaml(str(cfg))


def test_bad_provider_and_judge_rejected():
    with pytest.raises(ValueError):
        LLMAPIConfig(provider="nope")
    with pytest.raises(ValueError):
        LLMAPIConfig(judge="nope")
