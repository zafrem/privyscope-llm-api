from .base import Answer, HTTPProvider, ProviderError
from .claude import ClaudeProvider
from .gemini import GeminiProvider
from .openai import OpenAIProvider

_BY_NAME = {"openai": OpenAIProvider, "gemini": GeminiProvider, "claude": ClaudeProvider}


def make_provider(config, api_key: str) -> HTTPProvider:
    try:
        return _BY_NAME[config.provider](config, api_key)
    except KeyError:
        raise ProviderError(f"unknown provider {config.provider!r}") from None


__all__ = ["Answer", "HTTPProvider", "ProviderError", "OpenAIProvider", "GeminiProvider",
           "ClaudeProvider", "make_provider"]
