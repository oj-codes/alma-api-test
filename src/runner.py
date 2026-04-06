import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .clients import get_client
from .scenarios import get_user_messages, load_scenario

CONFIG_DIR = Path(__file__).parent.parent / "config"


@dataclass
class TurnResult:
    user_message: str
    assistant_response: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


@dataclass
class RunResult:
    model_key: str
    model_id: str
    display_name: str
    provider: str
    scenario: str
    system_prompt: str
    temperature: float
    max_tokens: int
    turns: list[TurnResult]
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_latency_ms: float
    timestamp: str


def load_models_config() -> dict:
    with open(CONFIG_DIR / "models.yaml") as f:
        return yaml.safe_load(f)["models"]


def load_defaults() -> dict:
    with open(CONFIG_DIR / "defaults.yaml") as f:
        return yaml.safe_load(f)


def load_system_prompt(path: str | None = None) -> str:
    if path:
        p = Path(path)
    else:
        p = CONFIG_DIR / "system_prompts" / "alma_default.txt"
    return p.read_text().strip()


def calculate_cost(input_tokens: int, output_tokens: int, pricing: dict) -> float:
    input_cost = (input_tokens / 1_000_000) * pricing["input_per_1m"]
    output_cost = (output_tokens / 1_000_000) * pricing["output_per_1m"]
    return input_cost + output_cost


def run_test(
    model_key: str,
    model_config: dict,
    scenario_name: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
) -> RunResult:
    """Run a multi-turn conversation test against a single model."""
    client = get_client(model_config["provider"], model_config["model_id"])
    user_messages = get_user_messages(scenario_name)

    turns = []
    conversation_history = []
    total_input = 0
    total_output = 0

    for user_msg in user_messages:
        conversation_history.append({"role": "user", "content": user_msg})

        response = client.chat(
            messages=conversation_history,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        conversation_history.append({"role": "assistant", "content": response.content})

        turns.append(TurnResult(
            user_message=user_msg,
            assistant_response=response.content,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        ))

        total_input += response.input_tokens
        total_output += response.output_tokens

    total_cost = calculate_cost(total_input, total_output, model_config["pricing"])
    avg_latency = sum(t.latency_ms for t in turns) / len(turns)

    return RunResult(
        model_key=model_key,
        model_id=model_config["model_id"],
        display_name=model_config["display_name"],
        provider=model_config["provider"],
        scenario=scenario_name,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        turns=turns,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_cost_usd=total_cost,
        avg_latency_ms=avg_latency,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def save_result(result: RunResult, output_dir: Path) -> Path:
    """Save a RunResult as JSON. Returns the file path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{result.model_key}_{result.scenario}.json"
    path = output_dir / filename
    with open(path, "w") as f:
        json.dump(asdict(result), f, indent=2)
    return path
