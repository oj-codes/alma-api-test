import pytest

from src.clients.base import ModelResponse
from src.clients.anthropic import AnthropicClient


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


class TestAnthropicClient:
    def test_instantiation(self):
        client = AnthropicClient()
        assert client.model_id == "claude-haiku-4-5-20251001"

    def test_custom_model_id(self):
        client = AnthropicClient(model_id="claude-sonnet-4-20250514")
        assert client.model_id == "claude-sonnet-4-20250514"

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
        assert response.model.startswith("claude-haiku")
