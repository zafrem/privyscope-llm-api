"""Encrypted storage for API keys. A key is never written in plain text.

Two backends, tried in this order:

``keyring``  The operating system's credential store (macOS Keychain, Windows Credential Locker,
             Linux Secret Service). The OS encrypts it and ties it to your login.
``file``     An encrypted vault file (AES-256-GCM, key derived from a passphrase with scrypt).
             Used when no OS store is available, for example on a headless server. The
             passphrase is asked for interactively, or read from ``PRIVYSCOPE_VAULT_PASSPHRASE``
             when there is no terminal. That variable holds the passphrase, never the API key,
             but anyone who can read it can open the vault, so prefer ``keyring`` where you can.

Keys are looked up by *name* (for example ``openai`` or ``work-claude``). Configs and
environment variables only ever carry the name. The key is not read from provider variables
such as ``OPENAI_API_KEY``, and it is never logged or put in a URL.
"""
from __future__ import annotations

import base64
import getpass
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

SERVICE = "privyscope-llm-api"
PASSPHRASE_ENV = "PRIVYSCOPE_VAULT_PASSPHRASE"
BACKEND_ENV = "PRIVYSCOPE_SECRET_BACKEND"   # "keyring" | "file" (default: auto)
_VERSION = 1
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 15, 8, 1


class SecretError(RuntimeError):
    """Raised for any vault problem. Messages never contain a key or passphrase."""


def vault_path() -> Path:
    env = os.environ.get("PRIVYSCOPE_HOME")
    base = Path(env) if env else (
        Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "privyscope"
    )
    return base / "llm-api" / "vault.enc"


def _check_name(name: str) -> str:
    if not name or name.startswith("_") or not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise SecretError("key names use letters, digits, '-', '_' and '.' only, and do not start with '_'")
    return name


# --------------------------------------------------------------------------- keyring backend
def _keyring():
    try:
        import keyring
        from keyring.backends import fail, null
    except ImportError as exc:
        raise SecretError("the keyring package is not installed") from exc
    backend = keyring.get_keyring()
    if isinstance(backend, (fail.Keyring, null.Keyring)):
        raise SecretError("no operating-system credential store is available")
    return keyring


class KeyringStore:
    name = "keyring"

    def __init__(self) -> None:
        self._kr = _keyring()

    def get(self, key_name: str) -> Optional[str]:
        return self._kr.get_password(SERVICE, _check_name(key_name))

    def set(self, key_name: str, secret: str) -> None:
        self._kr.set_password(SERVICE, _check_name(key_name), secret)
        self._index(add=key_name)

    def delete(self, key_name: str) -> None:
        try:
            self._kr.delete_password(SERVICE, _check_name(key_name))
        except self._kr.errors.PasswordDeleteError:
            raise SecretError(f"no key named {key_name!r}") from None
        self._index(remove=key_name)

    def names(self) -> List[str]:
        # OS stores cannot be enumerated portably; keep a name index (names only, not secrets).
        raw = self._kr.get_password(SERVICE, "__index__")
        return sorted(json.loads(raw)) if raw else []

    def _index(self, add: Optional[str] = None, remove: Optional[str] = None) -> None:
        names = set(self.names())
        if add:
            names.add(add)
        if remove:
            names.discard(remove)
        self._kr.set_password(SERVICE, "__index__", json.dumps(sorted(names)))


# --------------------------------------------------------------------------- encrypted file backend
def _passphrase(confirm: bool) -> str:
    env = os.environ.get(PASSPHRASE_ENV)
    if env:
        return env
    if not sys.stdin.isatty():
        raise SecretError(
            f"the encrypted vault needs a passphrase: run in a terminal, or set {PASSPHRASE_ENV}"
        )
    first = getpass.getpass("Vault passphrase: ")
    if not first:
        raise SecretError("empty passphrase")
    if confirm and getpass.getpass("Repeat passphrase: ") != first:
        raise SecretError("passphrases do not match")
    return first


def _derive(passphrase: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

    return Scrypt(salt=salt, length=32, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P).derive(
        passphrase.encode("utf-8")
    )


class FileStore:
    name = "file"

    def __init__(self, path: Optional[Path] = None) -> None:
        try:
            import cryptography  # noqa: F401
        except ImportError as exc:
            raise SecretError("the cryptography package is not installed") from exc
        self.path = Path(path) if path else vault_path()

    # -- crypto -----------------------------------------------------------
    def _load(self, passphrase: str) -> Dict[str, str]:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        try:
            blob = json.loads(self.path.read_text(encoding="utf-8"))
            salt, nonce, data = (base64.b64decode(blob[k]) for k in ("salt", "nonce", "data"))
        except (OSError, ValueError, KeyError):
            raise SecretError(f"vault file {self.path} is unreadable or corrupt") from None
        if blob.get("v") != _VERSION:
            raise SecretError(f"unsupported vault version {blob.get('v')!r}")
        try:
            plain = AESGCM(_derive(passphrase, salt)).decrypt(nonce, data, self.path.name.encode())
        except InvalidTag:
            raise SecretError("wrong passphrase, or the vault file was modified") from None
        return json.loads(plain.decode("utf-8"))

    def _save(self, secrets: Dict[str, str], passphrase: str) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        salt, nonce = os.urandom(16), os.urandom(12)
        data = AESGCM(_derive(passphrase, salt)).encrypt(
            nonce, json.dumps(secrets).encode("utf-8"), self.path.name.encode()
        )
        blob = {"v": _VERSION, "kdf": "scrypt", "salt": base64.b64encode(salt).decode(),
                "nonce": base64.b64encode(nonce).decode(), "data": base64.b64encode(data).decode()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".vault-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(blob, fh)
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
            os.replace(tmp, self.path)     # atomic: a crash never leaves a half-written vault
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _open(self, create: bool):
        exists = self.path.is_file()
        if not exists and not create:
            return {}, None
        pw = _passphrase(confirm=not exists)
        return (self._load(pw) if exists else {}), pw

    # -- store API --------------------------------------------------------
    def get(self, key_name: str) -> Optional[str]:
        secrets, _ = self._open(create=False)
        return secrets.get(_check_name(key_name))

    def set(self, key_name: str, secret: str) -> None:
        secrets, pw = self._open(create=True)
        secrets[_check_name(key_name)] = secret
        self._save(secrets, pw)

    def delete(self, key_name: str) -> None:
        secrets, pw = self._open(create=False)
        if _check_name(key_name) not in secrets:
            raise SecretError(f"no key named {key_name!r}")
        del secrets[key_name]
        self._save(secrets, pw)

    def names(self) -> List[str]:
        secrets, _ = self._open(create=False)
        return sorted(secrets)


# --------------------------------------------------------------------------- selection
def get_store(backend: Optional[str] = None):
    """The credential store to use: ``backend``, else ``$PRIVYSCOPE_SECRET_BACKEND``, else auto."""
    choice = (backend or os.environ.get(BACKEND_ENV) or "auto").lower()
    if choice == "keyring":
        return KeyringStore()
    if choice == "file":
        return FileStore()
    if choice != "auto":
        raise SecretError(f"unknown backend {choice!r}; use keyring, file or auto")
    try:
        return KeyringStore()
    except SecretError:
        return FileStore()


def get_key(key_name: str, backend: Optional[str] = None) -> str:
    secret = get_store(backend).get(key_name)
    if not secret:
        raise SecretError(
            f"no API key named {key_name!r}; store one with: python -m privyscope_llm_api key set {key_name}"
        )
    return secret
