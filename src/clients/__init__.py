from .base import BaseClient, ModelResponse
from .anthropic import AnthropicClient
from .openai_client import OpenAIClient
from .google import GoogleClient
from .together import TogetherClient

_PROVIDERS = {
    "anthropic": AnthropicClient,
    "openai": OpenAIClient,
    "google": GoogleClient,
    "together": TogetherClient,
}


def get_client(provider: str, model_id: str) -> BaseClient:
    """Return the right client class for a given provider name."""
    if provider not in _PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(_PROVIDERS.keys())}")
    return _PROVIDERS[provider](model_id=model_id)
