# privyscope-llm-api

Verify [privyscope](https://github.com/zafrem/privyscope) detections with an online LLM: **OpenAI, Gemini
or Claude**. For each span the NER model found, the LLM answers one short question ("is this really a
`<label>`?") and a wrong one is dropped. Its local counterpart is `privyscope-llm-local`.

> Formerly `privyscope-hybrid-jev` (a trained local scorer). That code is gone; this package is a rewrite.

```bash
pip install privyscope-llm-api           # or: privyscope stages install llm-api
privyscope stages configure llm-api provider=claude model=<model id> consent=true
privyscope stages key llm-api set claude # hidden prompt; the key is stored encrypted
python -m privyscope_llm_api test        # one real call to check provider, model and key
```

## Data leaves your machine

This stage sends candidate text to a third party. It is therefore off until you set `consent: true`.
To send less, the context around a candidate is only 80 characters and **every other detected span in it is
replaced by `<LABEL>`**, so a phone number or e-mail next to a name is not sent. The candidate itself is sent,
because the model cannot judge it otherwise. Regex hits are not sent at all (`skip_verified`). Do not use this
stage on data that must not leave your environment.

## API keys are stored encrypted

A key is never written to a config file or an environment variable, and provider variables such as
`OPENAI_API_KEY` are not read. Configs carry only the key's **name**; a plain `api_key:` in a YAML file is
refused with an error. Keys are read from a hidden prompt (or `--stdin`), never from command-line arguments.

| Backend | Where the key lives | Encryption |
|---|---|---|
| `keyring` (used when available) | macOS Keychain, Windows Credential Locker, Linux Secret Service | by the operating system, tied to your login |
| `file` (fallback, e.g. headless Linux) | `~/.config/privyscope/llm-api/vault.enc`, mode 0600 | AES-256-GCM, key from your passphrase via scrypt; key names are encrypted too |

```bash
privyscope stages key llm-api set openai            # same as: python -m privyscope_llm_api key set openai
privyscope stages key llm-api list                  # names only
privyscope stages key llm-api delete openai
privyscope stages key llm-api backend               # which backend is active
printf '%s' "$KEY" | python -m privyscope_llm_api key set openai --stdin   # for scripts
```

The `file` backend asks for its passphrase in the terminal. With no terminal (a server) it reads
`PRIVYSCOPE_VAULT_PASSPHRASE`; that variable holds the passphrase, not the API key, but anyone who can read
it can open the vault, so prefer `keyring` where you can. Force a backend with `--backend` or
`PRIVYSCOPE_SECRET_BACKEND=keyring|file`. Error messages and logs never contain a key; HTTP error bodies
are scrubbed of it. While the stage runs, the key is held in process memory, as with any client.

## Providers and models

Set `provider` (`openai`, `gemini`, `claude`) and `model` exactly as the provider names it. There is no
default model, so nothing goes stale. Optional `base_url` points an OpenAI-style gateway, proxy or regional
endpoint. The key goes in a request header (never in a URL).

| Provider | Endpoint | Token probabilities |
|---|---|---|
| `openai` | `/chat/completions` | yes (`top_logprobs`) when the model supports it |
| `gemini` | `models/<model>:generateContent` | yes (`responseLogprobs`) when the model supports it |
| `claude` | `/messages` | no: the answer is a hard Y/N, so `none_threshold` acts as 0 or 1 |

Where probabilities exist, `none_threshold` is a real confidence cut. If a model rejects `temperature` or
`logprobs`, the request is retried once without it.

## Keeping the token bill small

- **Short prompt:** one fixed instruction line, then the category, the masked context and the candidate; the
  answer is capped at `max_output_tokens` (4). In my count this is about 74 prompt tokens per candidate for
  `judge: binary` and 153 for `judge: choice`, against 112 and 179 for llm-local (which sends a longer context).
- **Fewer calls:** regex hits are not sent; `max_candidates` (32) caps calls per text and the rest pass
  through unchecked; identical asks are answered from a cache (`cache_size`).
- **Counters:** `LLMAPIStage.usage` has `calls`, `cache_hits`, `prompt_tokens`, `completion_tokens`,
  `skipped_over_cap`, from the provider's own usage report.

## Config

`privyscope stages configure llm-api KEY=VALUE ...` writes `~/.config/privyscope/stages/llm-api.yaml`, or set
`PRIVYSCOPE_LLM_API_CONFIG=/path/cfg.yaml`. Options: `provider`, `model`, `key_name` (default: the provider),
`consent`, `base_url`, `judge` (`binary`/`choice`), `none_threshold`, `skip_verified`, `mask_context`,
`context_chars`, `max_candidates`, `max_output_tokens`, `temperature`, `logprobs`, `cache_size`, `timeout`,
`concurrency`, `labels`.

```python
from privyscope import Privyscope
from privyscope_llm_api import LLMAPIConfig, LLMAPIStage

cfg = LLMAPIConfig(provider="claude", model="claude-haiku-5-5", consent=True)   # key from the vault
engine = Privyscope.from_pretrained(lang="en", stages=[LLMAPIStage(cfg)])
```

## Behaviour and limits

- If the key is missing, the config is invalid or consent is off, the stage stays off and logs why once.
- A provider error, or an answer that is not Y/N, keeps that span. An LLM failure never removes detections.
- **Tested against local fake servers only** (request shape, headers, parsing, retries, key scrubbing). It has
  not been run against the real OpenAI, Gemini or Claude services, and the token counts above were measured
  with a Qwen tokenizer, not those providers' tokenizers. Run `python -m privyscope_llm_api test` once with
  your own key before relying on it.
- The `privyscope-llm-local` module still takes an optional `api_key` in its config; use it for local servers only.

---

References: [Showcase](https://privyscope.codeforlife.dev/) · [privyscope (EN)](https://codeforlife.dev/ner-based-pii-openai-privacy-filter-analysis/) ([KO](https://codeforlife.dev/ner-%ea%b0%9c%ec%9d%b8%ec%a0%95%eb%b3%b4-%eb%b9%84%ec%8b%9d%eb%b3%84%ed%99%94-%ea%b8%b0%ec%88%a0-openai-privacy-filter-privyscope/)) · [JEV notes (EN)](https://codeforlife.dev/jev-concept-and-comparison-of-two-open-source/) ([KO](https://codeforlife.dev/jev-%ea%b0%9c%eb%85%90-%ec%a0%95%eb%a6%ac%ec%99%80-%eb%91%90-%ec%98%a4%ed%94%88%ec%86%8c%ec%8a%a4-%ea%b5%ac%ed%98%84-%eb%b9%84%ea%b5%90/)) · [codeforlife.dev](https://codeforlife.dev/)
