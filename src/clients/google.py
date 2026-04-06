import os
import time

from dotenv import load_dotenv

load_dotenv()

from google import genai
from google.genai import types

from .base import BaseClient, ModelResponse


class GoogleClient(BaseClient):
    def __init__(self, model_id: str = "gemini-2.5-flash"):
        self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        self.model_id = model_id

    def chat(
        self,
        messages: list[dict],
        system_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        # Convert messages to Gemini format
        contents = []
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=config,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        usage = response.usage_metadata

        return ModelResponse(
            content=response.text,
            input_tokens=usage.prompt_token_count,
            output_tokens=usage.candidates_token_count,
            model=self.model_id,
            latency_ms=latency_ms,
            raw_response={"text": response.text, "usage": {"prompt_tokens": usage.prompt_token_count, "completion_tokens": usage.candidates_token_count, "total_tokens": usage.total_token_count}},
        )
