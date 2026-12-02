import io

import pytest

from privyscope_llm_api import secrets
from privyscope_llm_api.__main__ import main

KEY = "sk-test-SECRET-1234567890"


@pytest.fixture
def vault(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVYSCOPE_HOME", str(tmp_path))
    monkeypatch.setenv(secrets.BACKEND_ENV, "file")
    monkeypatch.setenv(secrets.PASSPHRASE_ENV, "pw")
    return tmp_path


def test_key_set_from_stdin_list_backend_delete(vault, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(KEY + "\n"))
    assert main(["key", "set", "openai", "--stdin"]) == 0
    assert main(["key", "list"]) == 0 and main(["key", "backend"]) == 0
    out = capsys.readouterr()
    assert "openai" in out.out and "file" in out.out and KEY not in out.out + out.err
    assert all(KEY.encode() not in p.read_bytes() for p in vault.rglob("*") if p.is_file())
    assert main(["key", "delete", "openai"]) == 0
    assert main(["key", "delete", "openai"]) == 2           # already gone


def test_key_is_never_taken_from_arguments(vault):
    with pytest.raises(SystemExit):
        main(["key", "set", "openai", KEY])                 # a second positional is not accepted


def test_empty_stdin_key_rejected(vault, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert main(["key", "set", "openai", "--stdin"]) == 2


def test_test_command_needs_config_and_consent(vault, monkeypatch, tmp_path):
    monkeypatch.delenv("PRIVYSCOPE_LLM_API_CONFIG", raising=False)
    assert main(["test"]) == 2
    cfg = tmp_path / "c.yaml"
    cfg.write_text("provider: claude\nmodel: m\n")
    monkeypatch.setenv("PRIVYSCOPE_LLM_API_CONFIG", str(cfg))
    assert main(["test"]) == 2                               # consent still false
