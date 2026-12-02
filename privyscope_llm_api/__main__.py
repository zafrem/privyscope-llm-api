"""``python -m privyscope_llm_api key set|delete|list|backend`` and ``test``.

API keys are read from a hidden prompt (or one line of stdin with ``--stdin``), never from a
command-line argument, and stored encrypted (see ``secrets.py``).
"""
from __future__ import annotations

import argparse
import getpass
import sys

from .config import LLMAPIConfig
from .secrets import SecretError, get_store


def _read_secret(use_stdin: bool) -> str:
    if use_stdin:
        secret = sys.stdin.readline().strip()
    elif sys.stdin.isatty():
        secret = getpass.getpass("API key (hidden): ").strip()
    else:
        raise SecretError("no terminal: pipe the key in with --stdin")
    if not secret:
        raise SecretError("empty API key")
    return secret


def _cmd_key(args) -> int:
    store = get_store(args.backend)
    if args.action == "backend":
        print(store.name)
        return 0
    if args.action == "list":
        for name in store.names():
            print(name)
        return 0
    if args.action == "set":
        store.set(args.name, _read_secret(args.stdin))
        print(f"stored {args.name!r} encrypted in the {store.name} backend", file=sys.stderr)
        return 0
    store.delete(args.name)
    print(f"deleted {args.name!r}", file=sys.stderr)
    return 0


def _cmd_test(args) -> int:
    from .providers import ProviderError

    cfg = LLMAPIConfig.from_env()
    if not cfg.configured:
        print("not configured: set provider and model, e.g. "
              "privyscope stages configure llm-api provider=claude model=<model id> consent=true",
              file=sys.stderr)
        return 2
    if not cfg.consent:
        print("consent is false: set consent=true to allow sending text to the API", file=sys.stderr)
        return 2
    from .scorer import binary_prompt, p_yes

    try:
        ans = cfg.make_provider().ask(binary_prompt("PER", cfg.labels["PER"], "Call Alice Kim today.", "Alice Kim"))
        print(f"{cfg.provider}/{cfg.model}: reply {ans.text.strip()[:10]!r}, P(yes)={p_yes(ans):.3f}, "
              f"tokens in/out {ans.prompt_tokens}/{ans.completion_tokens}, "
              f"probabilities {'yes' if ans.logprobs else 'no (hard answer)'}")
    except (ProviderError, SecretError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="privyscope_llm_api")
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key", help="manage encrypted API keys")
    k.add_argument("action", choices=["set", "delete", "list", "backend"])
    k.add_argument("name", nargs="?", help="key name, e.g. openai (default: the provider name)")
    k.add_argument("--stdin", action="store_true", help="read the key from one line of stdin")
    k.add_argument("--backend", choices=["keyring", "file"], help="force a backend (default: auto)")
    sub.add_parser("test", help="make one real call with the configured provider, model and key")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "key":
            if args.action in ("set", "delete") and not args.name:
                ap.error(f"key {args.action} needs a name")
            return _cmd_key(args)
        return _cmd_test(args)
    except SecretError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
