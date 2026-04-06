from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parent.parent / "config"

DEFAULT_SCALES = [1_000, 10_000, 50_000, 100_000, 500_000]


def calculate_cost(input_tokens: int, output_tokens: int, pricing: dict) -> float:
    """Calculate cost in USD for a given token count and pricing config."""
    input_cost = (input_tokens / 1_000_000) * pricing["input_per_1m"]
    output_cost = (output_tokens / 1_000_000) * pricing["output_per_1m"]
    return input_cost + output_cost


def project_monthly_cost(
    cost_per_conversation: float,
    conversations_per_user_per_day: int = 3,
    scales: list[int] | None = None,
) -> dict[int, float]:
    """Project monthly costs at various daily active user scales.

    Returns a dict mapping DAU count to monthly cost in USD.
    Assumes 30 days per month.
    """
    if scales is None:
        scales = DEFAULT_SCALES

    monthly = {}
    for dau in scales:
        daily_cost = cost_per_conversation * conversations_per_user_per_day * dau
        monthly[dau] = daily_cost * 30
    return monthly


def load_pricing(models_yaml_path: str | Path | None = None) -> dict[str, dict]:
    """Load pricing from models.yaml. Returns dict keyed by model key.

    Each value has: provider, model_id, display_name, pricing (input_per_1m, output_per_1m)
    """
    if models_yaml_path is None:
        models_yaml_path = CONFIG_DIR / "models.yaml"

    with open(models_yaml_path) as f:
        return yaml.safe_load(f)["models"]
