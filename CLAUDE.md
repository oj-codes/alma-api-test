# CLAUDE.md — ALMA API Cost Testing

## Project Overview

This is a Python test harness for comparing real-world API costs and response quality across AI models for the ALMA conversational companion app. The goal is to produce hard cost/quality data to inform model selection.

## Tech Stack

- **Python 3.11+**
- **Dependencies:** anthropic, openai, google-genai, together, pyyaml, python-dotenv, rich (for CLI output)
- **Config format:** YAML for scenarios and model definitions
- **Output format:** JSON for raw data, Markdown for reports

## Key Conventions

- All API calls go through provider-specific client classes that inherit from a common base
- Cost calculations use pricing defined in `config/models.yaml` — never hardcoded
- Test results are stored as JSON in `results/<run-id>/` with one file per model
- Reports are generated from result JSON, never from live API calls

## Development Commands

```bash
uv sync --extra dev                        # Install with dev dependencies
uv run pytest tests/                       # Run tests
uv run python -m src --help                # See runner options
uv run python -m src.judge_cli --help      # See judge options
uv run python -m src.report --help         # See report options
```

---

## Implementation Plan — Prompt-by-Prompt

Each prompt below is a self-contained unit of work. After each, review the output, test it, and commit before moving to the next.

---

### Prompt 1: Project Scaffold ✅

> Set up the project scaffold for alma-api-test. Create:
> - `pyproject.toml` with project metadata, Python 3.11+ requirement, and dependencies: `anthropic`, `openai`, `google-genai`, `together`, `pyyaml`, `python-dotenv`, `rich`. Dev dependencies: `pytest`, `pytest-asyncio`.
> - `.env.example` with placeholder keys for: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `TOGETHER_API_KEY`
> - `.gitignore` for Python projects, plus ignoring `.env`, `results/` data files (but keep the directory via `.gitkeep`)
> - Empty `__init__.py` files to set up the package structure: `src/`, `src/clients/`, `tests/`
> - `config/defaults.yaml` with default test parameters: temperature 0.7, max_tokens 1024, turns 8
> - `config/models.yaml` with all model definitions including provider, model ID, display name, and per-token pricing (input/output per 1M tokens) for: Claude Opus 4, Claude Sonnet 4, Claude Haiku 3.5, GPT-4o, GPT-4o-mini, GPT-4.1, GPT-4.1-mini, GPT-4.1-nano, Gemini 2.5 Pro, Gemini 2.5 Flash, Llama 3.3 70B (Together), Llama 3.1 8B (Together), Mistral Large (Together), Mistral Small (Together), Qwen 2.5 72B (Together)
> - `results/.gitkeep`

---

### Prompt 2: Base Client and Anthropic Client ✅

> Create the API client abstraction layer:
> - `src/clients/base.py`: Abstract base class `BaseClient` with methods: `chat(messages, system_prompt, temperature, max_tokens) -> ModelResponse`. The `ModelResponse` dataclass should contain: `content` (str), `input_tokens` (int), `output_tokens` (int), `model` (str), `latency_ms` (float), `raw_response` (dict).
> - `src/clients/anthropic.py`: `AnthropicClient(BaseClient)` implementing the chat method using the `anthropic` SDK. Must extract token counts from the API response's `usage` field.
> - `tests/test_clients.py`: A test that verifies AnthropicClient can be instantiated and that ModelResponse fields are correct types. Include a simple integration test (marked with `@pytest.mark.integration`) that sends one message to Claude Haiku 3.5 and verifies a response comes back with token counts > 0.

---

### Prompt 3: OpenAI, Google, and Together Clients ✅

> Implement the remaining API clients:
> - `src/clients/openai.py`: `OpenAIClient(BaseClient)` using the `openai` SDK. Handle the chat completions API and extract token usage.
> - `src/clients/google.py`: `GoogleClient(BaseClient)` using the `google-genai` SDK. Handle Gemini's generateContent API and extract token counts from usage_metadata.
> - `src/clients/together.py`: `TogetherClient(BaseClient)` using the `together` SDK. This covers Llama, Mistral, and Qwen models. Extract token usage from the response.
> - `src/clients/__init__.py`: A factory function `get_client(provider: str) -> BaseClient` that returns the right client class based on provider name.
> - Add integration tests for each client (one cheap model per provider).

---

### Prompt 4: Test Scenarios ✅

> Create the ALMA conversation test scenarios:
> - `config/scenarios/casual_chat.yaml`: 8-turn casual daily check-in conversation. User messages should feel natural — like someone talking to a companion app about their day.
> - `config/scenarios/emotional_support.yaml`: 8-turn conversation where the user is going through a tough time and needs empathetic support. This tests the model's ability to be a caring companion.
> - `config/scenarios/daily_checkin.yaml`: 6-turn structured check-in — how are you feeling, what are your goals today, any blockers, etc. More structured than casual chat.
> - `config/scenarios/deep_conversation.yaml`: 10-turn deeper conversation about life goals, values, or a personal dilemma. Tests the model's ability to engage meaningfully over longer exchanges.
> - `src/scenarios.py`: A loader that reads scenario YAML files and validates their structure. Should return a list of user messages for a given scenario name.
> - Also create a `config/system_prompts/alma_default.txt` containing ALMA's default system prompt — a warm, supportive AI companion that remembers context within the conversation, asks thoughtful follow-up questions, and avoids being preachy or generic.

---

### Prompt 5: Test Runner ✅

> Build the test runner that executes scenarios against models:
> - `src/runner.py`: Main runner module with a `run_test(model_config, scenario, system_prompt, params) -> TestResult` function. It should:
>   - Build the conversation turn by turn (send user message, get response, append to history, repeat)
>   - Track per-turn and total token usage and latency
>   - Return a `TestResult` dataclass containing: model name, scenario name, list of turns (each with user message, assistant response, tokens, latency), total input/output tokens, total cost (calculated from pricing config), and timestamp.
> - Add a `__main__.py` entry point so it can be run as `python -m src.runner` with CLI args:
>   - `--scenario` (name or "all")
>   - `--models` (space-separated model IDs, or "all")
>   - `--temperature`, `--max-tokens` (override defaults)
>   - `--system-prompt` (path to custom system prompt file, defaults to alma_default.txt)
>   - `--output-dir` (defaults to `results/`)
> - Save results as JSON files: `results/<timestamp>/<model-id>_<scenario>.json`
> - Print a summary table to the terminal using `rich` showing model, scenario, total tokens, cost, and avg latency.

---

### Prompt 6: Cost Calculator ✅

> Build the cost calculation and projection module:
> - `src/cost.py`: Functions to:
>   - `calculate_cost(input_tokens, output_tokens, model_pricing) -> float` — returns cost in dollars
>   - `project_monthly_cost(cost_per_conversation, conversations_per_user_per_day, active_users) -> dict` — returns projected monthly costs at different scales
>   - `load_pricing(models_yaml_path) -> dict` — loads pricing from config
> - The projection function should calculate for: 1K, 10K, 50K, 100K, and 500K daily active users, assuming a configurable number of conversations per user per day (default: 3).
> - Add unit tests in `tests/test_cost.py` that verify cost calculations match expected values for known token counts and pricing.

---

### Prompt 7: LLM-as-Judge Quality Scorer ✅

> Build the quality scoring module:
> - `src/judge.py`: Uses a model (default: Claude Sonnet 4) to rate conversation quality on these dimensions, each scored 1-10:
>   - **Empathy**: Does the response feel caring and emotionally attuned?
>   - **Naturalness**: Does it sound like a real conversation, not a corporate chatbot?
>   - **Helpfulness**: Does it actually address what the user said?
>   - **Engagement**: Does it keep the conversation going with good follow-ups?
>   - **Overall**: Overall quality as a companion AI response.
> - The judge should evaluate each assistant turn independently and also give an overall conversation score.
> - Include a `human_rating` field (nullable) in the result schema so human scores can be added later.
> - Save judge results alongside the test results JSON.
> - Add a CLI entry point: `python -m src.judge_cli --run-dir results/<timestamp>` that scores all results in a run directory.

---

### Prompt 8: Report Generator ✅

> Build the markdown report generator:
> - `src/report.py`: Reads all result JSON files from a run directory and generates a comprehensive markdown report containing:
>   - **Executive summary**: Top-line findings (cheapest, best quality, best value)
>   - **Cost comparison table**: Model, cost per conversation, input/output token breakdown
>   - **Monthly cost projections table**: Models as rows, user scales as columns
>   - **Quality scores table**: Models vs quality dimensions
>   - **Cost vs quality scatter** (described in text — e.g., "Model X offers 85% of the quality at 20% of the cost")
>   - **Per-scenario breakdown**: How each model performed on each scenario
>   - **Recommendations**: Tiered suggestions (budget, balanced, premium)
>   - **Raw data appendix**: Full conversation logs (collapsed/expandable if possible in markdown)
> - CLI entry point: `python -m src.report --run-dir results/<timestamp> --output results/<timestamp>/report.md`
> - The report should be self-contained and readable by a non-technical co-founder.

---

### Prompt 9: First Full Test Run and Refinement ✅

> This is a manual step. Run the full pipeline:
> ```bash
> # Test with a subset first
> python -m src.runner --scenario casual_chat --models claude-sonnet-4 gpt-4o gemini-2.5-flash llama-3.3-70b
>
> # Score the results
> python -m src.judge_cli --run-dir results/latest
>
> # Generate report
> python -m src.report --run-dir results/latest
> ```
> Review the report, adjust system prompts or scenarios as needed, then run the full suite across all models and scenarios.

---

### Prompt 10: Full Run + Final Report ✅

> Run all models against all scenarios, score everything, and generate the final comparative report:
> ```bash
> python -m src.runner --scenario all --models all
> python -m src.judge_cli --run-dir results/latest
> python -m src.report --run-dir results/latest --output results/latest/final_report.md
> ```
> The final report should be the deliverable you share with your co-founder.
