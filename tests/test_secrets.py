import json
import os

import keyring
import pytest
from keyring.backend import KeyringBackend

from privyscope_llm_api import secrets
from privyscope_llm_api.secrets import FileStore, KeyringStore, SecretError

KEY = "sk-test-SECRET-1234567890"


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self):
        self.d = {}

    def get_password(self, service, username):
        return self.d.get((service, username))

    def set_password(self, service, username, password):
        self.d[(service, username)] = password

    def delete_password(self, service, username):
        try:
            del self.d[(service, username)]
        except KeyError:
            raise keyring.errors.PasswordDeleteError("missing") from None


@pytest.fixture
def mem(monkeypatch):
    backend = MemoryKeyring()
    keyring.set_keyring(backend)
    return backend


@pytest.fixture
def vault_env(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVYSCOPE_HOME", str(tmp_path))
    monkeypatch.setenv(secrets.PASSPHRASE_ENV, "correct horse")
    return tmp_path


def test_file_vault_never_contains_the_key_in_plain_text(vault_env):
    store = FileStore()
    store.set("openai", KEY)
    raw = store.path.read_bytes()
    assert KEY.encode() not in raw and b"openai" not in raw   # key and even its name are encrypted
    assert json.loads(raw)["kdf"] == "scrypt"
    assert store.get("openai") == KEY
    if os.name != "nt":  # Windows has no POSIX mode bits; the vault is encrypted regardless
        assert (store.path.stat().st_mode & 0o777) == 0o600


def test_wrong_passphrase_and_tampering_are_rejected(vault_env, monkeypatch):
    store = FileStore()
    store.set("openai", KEY)
    monkeypatch.setenv(secrets.PASSPHRASE_ENV, "wrong")
    with pytest.raises(SecretError) as err:
        FileStore().get("openai")
    assert KEY not in str(err.value)
    monkeypatch.setenv(secrets.PASSPHRASE_ENV, "correct horse")
    blob = json.loads(store.path.read_text())
    blob["data"] = blob["data"][:-4] + "AAAA"
    store.path.write_text(json.dumps(blob))
    with pytest.raises(SecretError):
        FileStore().get("openai")


def test_file_vault_list_delete_and_missing(vault_env):
    store = FileStore()
    store.set("a", "1")
    store.set("b", "2")
    assert store.names() == ["a", "b"]
    store.delete("a")
    assert store.get("a") is None and store.names() == ["b"]
    with pytest.raises(SecretError):
        store.delete("a")


def test_file_vault_without_passphrase_or_terminal_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVYSCOPE_HOME", str(tmp_path))
    monkeypatch.delenv(secrets.PASSPHRASE_ENV, raising=False)
    monkeypatch.setattr(secrets.sys.stdin, "isatty", lambda: False)
    with pytest.raises(SecretError):
        FileStore().set("openai", KEY)


def test_keyring_backend_roundtrip_and_index(mem):
    store = KeyringStore()
    store.set("claude", KEY)
    assert store.get("claude") == KEY and store.names() == ["claude"]
    assert KEY not in mem.d[(secrets.SERVICE, "__index__")]   # the index holds names only
    store.delete("claude")
    assert store.names() == [] and store.get("claude") is None


def test_auto_prefers_keyring_and_falls_back_to_file(mem, vault_env):
    assert secrets.get_store().name == "keyring"
    keyring.set_keyring(keyring.backends.fail.Keyring())
    assert secrets.get_store().name == "file"


@pytest.mark.parametrize("bad", ["", "_x", "a b", "a/b", "__index__"])
def test_bad_key_names_rejected(bad):
    with pytest.raises(SecretError):
        secrets._check_name(bad)


def test_get_key_missing_has_helpful_message(mem):
    with pytest.raises(SecretError, match="key set"):
        secrets.get_key("nope")
