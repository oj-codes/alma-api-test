import time

import anthropic
from dotenv import load_dotenv

load_dotenv()

from .base import BaseClient, ModelResponse


class AnthropicClient(BaseClient):
    def __init__(self, model_id: str = "claude-haiku-4-5-20251001"):
        self.client = anthropic.Anthropic()
        self.model_id = model_id

    def chat(
        self,
        messages: list[dict],
        system_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        start = time.perf_counter()
        response = self.client.messages.create(
            model=self.model_id,
            system=system_prompt,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        return ModelResponse(
            content=response.content[0].text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
            latency_ms=latency_ms,
            raw_response=response.model_dump(),
        )
