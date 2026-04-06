from pathlib import Path

import yaml

SCENARIOS_DIR = Path(__file__).parent.parent / "config" / "scenarios"


def load_scenario(name: str) -> dict:
    """Load and validate a scenario YAML file by name."""
    path = SCENARIOS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Scenario not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    _validate(data, name)
    return data


def get_user_messages(name: str) -> list[str]:
    """Return just the user message strings for a given scenario."""
    scenario = load_scenario(name)
    return [turn["content"] for turn in scenario["turns"]]


def list_scenarios() -> list[str]:
    """Return names of all available scenarios."""
    return sorted(p.stem for p in SCENARIOS_DIR.glob("*.yaml"))


def _validate(data: dict, name: str) -> None:
    """Validate scenario structure."""
    if "name" not in data:
        raise ValueError(f"Scenario {name} missing 'name' field")
    if "turns" not in data:
        raise ValueError(f"Scenario {name} missing 'turns' field")
    if not isinstance(data["turns"], list) or len(data["turns"]) == 0:
        raise ValueError(f"Scenario {name} must have at least one turn")

    for i, turn in enumerate(data["turns"]):
        if "role" not in turn or "content" not in turn:
            raise ValueError(f"Scenario {name}, turn {i}: missing 'role' or 'content'")
        if turn["role"] != "user":
            raise ValueError(f"Scenario {name}, turn {i}: role must be 'user' (assistant responses are generated)")
