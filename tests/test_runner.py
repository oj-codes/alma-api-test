import json
import pytest
from pathlib import Path

from src.cost import calculate_cost
from src.runner import (
    TurnResult,
    RunResult,
    load_models_config,
    load_defaults,
    load_system_prompt,
    save_result,
)


class TestCalculateCost:
    def test_known_values(self):
        pricing = {"input_per_1m": 3.00, "output_per_1m": 15.00}
        # 1000 input tokens = $0.003, 500 output tokens = $0.0075
        cost = calculate_cost(1000, 500, pricing)
        assert abs(cost - 0.0105) < 1e-9

    def test_zero_tokens(self):
        pricing = {"input_per_1m": 3.00, "output_per_1m": 15.00}
        assert calculate_cost(0, 0, pricing) == 0.0


class TestLoadConfigs:
    def test_load_models(self):
        models = load_models_config()
        assert "claude-sonnet-4" in models
        assert "gpt-4o" in models
        assert models["claude-sonnet-4"]["provider"] == "anthropic"

    def test_load_defaults(self):
        defaults = load_defaults()
        assert "temperature" in defaults
        assert "max_tokens" in defaults

    def test_load_system_prompt(self):
        prompt = load_system_prompt()
        assert "ALMA" in prompt
        assert len(prompt) > 100


class TestSaveResult:
    def test_saves_json(self, tmp_path):
        result = RunResult(
            model_key="test-model",
            model_id="test-id",
            display_name="Test Model",
            provider="test",
            scenario="casual_chat",
            system_prompt="test prompt",
            temperature=0.7,
            max_tokens=1024,
            turns=[
                TurnResult(
                    user_message="hi",
                    assistant_response="hello",
                    input_tokens=10,
                    output_tokens=5,
                    latency_ms=100.0,
                )
            ],
            total_input_tokens=10,
            total_output_tokens=5,
            total_cost_usd=0.001,
            avg_latency_ms=100.0,
            timestamp="2025-04-05T00:00:00+00:00",
        )

        path = save_result(result, tmp_path)
        assert path.exists()
        assert path.name == "test-model_casual_chat.json"

        data = json.loads(path.read_text())
        assert data["model_key"] == "test-model"
        assert len(data["turns"]) == 1
        assert data["total_cost_usd"] == 0.001
