import time

import together
from dotenv import load_dotenv

load_dotenv()

from .base import BaseClient, ModelResponse


class TogetherClient(BaseClient):
    def __init__(self, model_id: str = "meta-llama/Llama-3.3-70B-Instruct-Turbo"):
        self.client = together.Together()
        self.model_id = model_id

    def chat(
        self,
        messages: list[dict],
        system_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=full_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        return ModelResponse(
            content=response.choices[0].message.content,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            model=response.model,
            latency_ms=latency_ms,
            raw_response=response.model_dump(),
        )
