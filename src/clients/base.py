from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ModelResponse:
    content: str
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float
    raw_response: dict


class BaseClient(ABC):
    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        system_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> ModelResponse:
        ...
