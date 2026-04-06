import pytest

from src.clients import get_client, ModelResponse
from src.clients.anthropic import AnthropicClient
from src.clients.openai_client import OpenAIClient
from src.clients.google import GoogleClient
from src.clients.together import TogetherClient


class TestModelResponse:
    def test_fields(self):
        r = ModelResponse(
            content="hello",
            input_tokens=10,
            output_tokens=5,
            model="test-model",
            latency_ms=100.0,
            raw_response={"id": "123"},
        )
        assert isinstance(r.content, str)
        assert isinstance(r.input_tokens, int)
        assert isinstance(r.output_tokens, int)
        assert isinstance(r.model, str)
        assert isinstance(r.latency_ms, float)
        assert isinstance(r.raw_response, dict)


class TestGetClient:
    def test_factory_anthropic(self):
        client = get_client("anthropic", "claude-haiku-4-5-20251001")
        assert isinstance(client, AnthropicClient)

    def test_factory_openai(self):
        client = get_client("openai", "gpt-4o-mini")
        assert isinstance(client, OpenAIClient)

    def test_factory_google(self):
        client = get_client("google", "gemini-2.5-flash")
        assert isinstance(client, GoogleClient)

    def test_factory_together(self):
        client = get_client("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo")
        assert isinstance(client, TogetherClient)

    def test_factory_unknown(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_client("unknown", "some-model")


class TestAnthropicClient:
    def test_instantiation(self):
        client = AnthropicClient()
        assert client.model_id == "claude-haiku-4-5-20251001"

    @pytest.mark.integration
    def test_chat(self):
        client = AnthropicClient()
        response = client.chat(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            system_prompt="You are a helpful assistant.",
            temperature=0.0,
            max_tokens=32,
        )
        assert isinstance(response, ModelResponse)
        assert len(response.content) > 0
        assert response.input_tokens > 0
        assert response.output_tokens > 0
        assert response.latency_ms > 0


class TestOpenAIClient:
    def test_instantiation(self):
        client = OpenAIClient()
        assert client.model_id == "gpt-4o-mini"

    @pytest.mark.integration
    def test_chat(self):
        client = OpenAIClient()
        response = client.chat(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            system_prompt="You are a helpful assistant.",
            temperature=0.0,
            max_tokens=32,
        )
        assert isinstance(response, ModelResponse)
        assert len(response.content) > 0
        assert response.input_tokens > 0
        assert response.output_tokens > 0
        assert response.latency_ms > 0


class TestGoogleClient:
    def test_instantiation(self):
        client = GoogleClient()
        assert client.model_id == "gemini-2.5-flash"

    @pytest.mark.integration
    def test_chat(self):
        client = GoogleClient()
        response = client.chat(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            system_prompt="You are a helpful assistant.",
            temperature=0.0,
            max_tokens=32,
        )
        assert isinstance(response, ModelResponse)
        assert len(response.content) > 0
        assert response.input_tokens > 0
        assert response.output_tokens > 0
        assert response.latency_ms > 0


class TestTogetherClient:
    def test_instantiation(self):
        client = TogetherClient()
        assert client.model_id == "meta-llama/Llama-3.3-70B-Instruct-Turbo"

    @pytest.mark.integration
    def test_chat(self):
        client = TogetherClient()
        response = client.chat(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            system_prompt="You are a helpful assistant.",
            temperature=0.0,
            max_tokens=32,
        )
        assert isinstance(response, ModelResponse)
        assert len(response.content) > 0
        assert response.input_tokens > 0
        assert response.output_tokens > 0
        assert response.latency_ms > 0
