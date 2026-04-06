import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .cost import project_monthly_cost

CONFIG_DIR = Path(__file__).parent.parent / "config"


def load_defaults() -> dict:
    with open(CONFIG_DIR / "defaults.yaml") as f:
        return yaml.safe_load(f)


def load_run_data(run_dir: Path) -> tuple[list[dict], list[dict]]:
    """Load all run results and score files from a directory."""
    results = []
    scores = []

    for f in sorted(run_dir.glob("*.json")):
        data = json.loads(f.read_text())
        if f.name.endswith("_scores.json"):
            scores.append(data)
        else:
            results.append(data)

    return results, scores


def _fmt_cost(cost: float) -> str:
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def _fmt_monthly(cost: float) -> str:
    if cost >= 1_000_000:
        return f"${cost / 1_000_000:.1f}M"
    if cost >= 1_000:
        return f"${cost / 1_000:.1f}K"
    return f"${cost:.0f}"


def _fmt_dau(n: int) -> str:
    if n >= 1_000:
        return f"{n // 1_000}K"
    return str(n)


def _find_score(scores: list[dict], model_key: str, scenario: str) -> dict | None:
    for s in scores:
        if s["model_key"] == model_key and s["scenario"] == scenario:
            return s
    return None


def _avg_cost_by_model(results: list[dict]) -> dict[str, dict]:
    """Aggregate results by model, averaging across scenarios."""
    by_model = {}
    for r in results:
        key = r["model_key"]
        if key not in by_model:
            by_model[key] = {
                "display_name": r["display_name"],
                "provider": r["provider"],
                "costs": [],
                "input_tokens": [],
                "output_tokens": [],
                "latencies": [],
            }
        by_model[key]["costs"].append(r["total_cost_usd"])
        by_model[key]["input_tokens"].append(r["total_input_tokens"])
        by_model[key]["output_tokens"].append(r["total_output_tokens"])
        by_model[key]["latencies"].append(r["avg_latency_ms"])

    for key, data in by_model.items():
        n = len(data["costs"])
        data["avg_cost"] = sum(data["costs"]) / n
        data["avg_input"] = sum(data["input_tokens"]) / n
        data["avg_output"] = sum(data["output_tokens"]) / n
        data["avg_latency"] = sum(data["latencies"]) / n

    return by_model


def _avg_scores_by_model(scores: list[dict]) -> dict[str, dict]:
    """Aggregate quality scores by model, averaging across scenarios."""
    by_model = {}
    dims = ["empathy", "naturalness", "helpfulness", "engagement", "overall"]

    for s in scores:
        key = s["model_key"]
        if key not in by_model:
            by_model[key] = {d: [] for d in dims}
        cs = s["conversation_score"]
        for d in dims:
            by_model[key][d].append(cs[d])

    averaged = {}
    for key, data in by_model.items():
        averaged[key] = {}
        for d in dims:
            vals = data[d]
            averaged[key][d] = sum(vals) / len(vals) if vals else 0

    return averaged


def generate_report(run_dir: Path, conversations_per_day: int = 3) -> str:
    """Generate a full markdown report from a run directory."""
    results, scores = load_run_data(run_dir)

    if not results:
        return "# ALMA API Cost Report\n\nNo results found."

    by_model = _avg_cost_by_model(results)
    score_avgs = _avg_scores_by_model(scores) if scores else {}

    sections = [
        _header(run_dir, results),
        _executive_summary(by_model, score_avgs),
        _cost_comparison(by_model),
        _monthly_projections(by_model, conversations_per_day),
    ]

    if score_avgs:
        sections.append(_quality_scores(score_avgs))
        sections.append(_cost_vs_quality(by_model, score_avgs))

    sections.append(_per_scenario_breakdown(results, scores))
    sections.append(_recommendations(by_model, score_avgs))
    sections.append(_conversation_logs(results))

    return "\n\n---\n\n".join(sections)


def _header(run_dir: Path, results: list[dict]) -> str:
    models = sorted(set(r["display_name"] for r in results))
    scenarios = sorted(set(r["scenario"] for r in results))
    timestamp = results[0].get("timestamp", "unknown")

    return f"""# ALMA API Cost & Quality Report

**Generated:** {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
**Test run:** {run_dir.name}
**Models tested:** {len(models)} ({', '.join(models)})
**Scenarios:** {len(scenarios)} ({', '.join(scenarios)})
**Run timestamp:** {timestamp}"""


def _executive_summary(by_model: dict, score_avgs: dict) -> str:
    # Find cheapest
    cheapest = min(by_model.items(), key=lambda x: x[1]["avg_cost"])
    most_expensive = max(by_model.items(), key=lambda x: x[1]["avg_cost"])

    lines = [
        "## Executive Summary",
        "",
        f"- **Cheapest model:** {cheapest[1]['display_name']} at {_fmt_cost(cheapest[1]['avg_cost'])}/conversation",
        f"- **Most expensive:** {most_expensive[1]['display_name']} at {_fmt_cost(most_expensive[1]['avg_cost'])}/conversation",
        f"- **Cost range:** {most_expensive[1]['avg_cost'] / cheapest[1]['avg_cost']:.1f}x difference between cheapest and most expensive",
    ]

    if score_avgs:
        best_quality = max(score_avgs.items(), key=lambda x: x[1]["overall"])
        lines.append(f"- **Highest quality:** {best_quality[0]} (overall: {best_quality[1]['overall']:.1f}/10)")

        # Best value = highest overall / cost ratio
        value_scores = {}
        for key in score_avgs:
            if key in by_model and by_model[key]["avg_cost"] > 0:
                value_scores[key] = score_avgs[key]["overall"] / by_model[key]["avg_cost"]
        if value_scores:
            best_value = max(value_scores.items(), key=lambda x: x[1])
            lines.append(f"- **Best value:** {best_value[0]} (highest quality-to-cost ratio)")

    return "\n".join(lines)


def _cost_comparison(by_model: dict) -> str:
    lines = [
        "## Cost Comparison",
        "",
        "| Model | Provider | Avg Cost/Convo | Avg Input Tokens | Avg Output Tokens | Avg Latency |",
        "|---|---|---:|---:|---:|---:|",
    ]

    sorted_models = sorted(by_model.items(), key=lambda x: x[1]["avg_cost"])
    for key, data in sorted_models:
        lines.append(
            f"| {data['display_name']} | {data['provider']} | "
            f"{_fmt_cost(data['avg_cost'])} | "
            f"{data['avg_input']:,.0f} | "
            f"{data['avg_output']:,.0f} | "
            f"{data['avg_latency']:,.0f}ms |"
        )

    return "\n".join(lines)


def _monthly_projections(by_model: dict, conversations_per_day: int) -> str:
    lines = [
        "## Monthly Cost Projections",
        "",
        f"*Assuming {conversations_per_day} conversations per user per day, 30 days/month.*",
        "",
        "| Model | 1K DAU | 10K DAU | 50K DAU | 100K DAU | 500K DAU |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    sorted_models = sorted(by_model.items(), key=lambda x: x[1]["avg_cost"])
    for key, data in sorted_models:
        projections = project_monthly_cost(
            data["avg_cost"],
            conversations_per_day,
        )
        row = f"| {data['display_name']}"
        for scale in [1_000, 10_000, 50_000, 100_000, 500_000]:
            row += f" | {_fmt_monthly(projections[scale])}"
        row += " |"
        lines.append(row)

    return "\n".join(lines)


def _quality_scores(score_avgs: dict) -> str:
    lines = [
        "## Quality Scores",
        "",
        "*Rated by Claude Sonnet 4 (LLM-as-judge), 1-10 scale.*",
        "",
        "| Model | Empathy | Naturalness | Helpfulness | Engagement | Overall |",
        "|---|:---:|:---:|:---:|:---:|:---:|",
    ]

    sorted_models = sorted(score_avgs.items(), key=lambda x: x[1]["overall"], reverse=True)
    for key, s in sorted_models:
        lines.append(
            f"| {key} | {s['empathy']:.1f} | {s['naturalness']:.1f} | "
            f"{s['helpfulness']:.1f} | {s['engagement']:.1f} | **{s['overall']:.1f}** |"
        )

    return "\n".join(lines)


def _cost_vs_quality(by_model: dict, score_avgs: dict) -> str:
    lines = [
        "## Cost vs Quality Analysis",
        "",
    ]

    # Build comparison pairs
    entries = []
    for key in score_avgs:
        if key in by_model:
            entries.append({
                "key": key,
                "display_name": by_model[key]["display_name"],
                "cost": by_model[key]["avg_cost"],
                "quality": score_avgs[key]["overall"],
            })

    if len(entries) < 2:
        lines.append("Not enough data for comparison.")
        return "\n".join(lines)

    entries.sort(key=lambda x: x["cost"])
    best_quality = max(entries, key=lambda x: x["quality"])

    for entry in entries:
        if entry["key"] == best_quality["key"]:
            continue
        quality_pct = (entry["quality"] / best_quality["quality"]) * 100
        cost_pct = (entry["cost"] / best_quality["cost"]) * 100
        lines.append(
            f"- **{entry['display_name']}** offers {quality_pct:.0f}% of the quality "
            f"of {best_quality['display_name']} at {cost_pct:.0f}% of the cost"
        )

    return "\n".join(lines)


def _per_scenario_breakdown(results: list[dict], scores: list[dict]) -> str:
    scenarios = sorted(set(r["scenario"] for r in results))
    lines = ["## Per-Scenario Breakdown"]

    for scenario in scenarios:
        lines.append(f"\n### {scenario.replace('_', ' ').title()}")
        lines.append("")
        lines.append("| Model | Cost | Input Tokens | Output Tokens | Latency |")
        lines.append("|---|---:|---:|---:|---:|")

        scenario_results = sorted(
            [r for r in results if r["scenario"] == scenario],
            key=lambda x: x["total_cost_usd"],
        )

        for r in scenario_results:
            score = _find_score(scores, r["model_key"], r["scenario"])
            quality_note = ""
            if score:
                quality_note = f" (quality: {score['conversation_score']['overall']}/10)"

            lines.append(
                f"| {r['display_name']}{quality_note} | "
                f"{_fmt_cost(r['total_cost_usd'])} | "
                f"{r['total_input_tokens']:,} | "
                f"{r['total_output_tokens']:,} | "
                f"{r['avg_latency_ms']:,.0f}ms |"
            )

    return "\n".join(lines)


def _recommendations(by_model: dict, score_avgs: dict) -> str:
    lines = [
        "## Recommendations",
        "",
    ]

    sorted_by_cost = sorted(by_model.items(), key=lambda x: x[1]["avg_cost"])

    if score_avgs:
        sorted_by_quality = sorted(score_avgs.items(), key=lambda x: x[1]["overall"], reverse=True)

        # Budget pick: cheapest with acceptable quality (>= 6/10)
        budget_pick = None
        for key, data in sorted_by_cost:
            if key in score_avgs and score_avgs[key]["overall"] >= 6:
                budget_pick = (key, data, score_avgs[key])
                break

        # Premium pick: highest quality
        premium_key = sorted_by_quality[0][0]
        premium_pick = (premium_key, by_model.get(premium_key, {}), score_avgs[premium_key])

        # Balanced: best quality/cost ratio
        value_scores = {}
        for key in score_avgs:
            if key in by_model and by_model[key]["avg_cost"] > 0:
                value_scores[key] = score_avgs[key]["overall"] / by_model[key]["avg_cost"]
        balanced_key = max(value_scores, key=value_scores.get) if value_scores else None

        if budget_pick:
            lines.append(
                f"**Budget:** {budget_pick[1]['display_name']} — "
                f"{_fmt_cost(budget_pick[1]['avg_cost'])}/convo, "
                f"quality {budget_pick[2]['overall']:.1f}/10. "
                f"Good enough for most use cases at the lowest cost."
            )
            lines.append("")

        if balanced_key and balanced_key in by_model:
            bal_data = by_model[balanced_key]
            lines.append(
                f"**Balanced:** {bal_data['display_name']} — "
                f"{_fmt_cost(bal_data['avg_cost'])}/convo, "
                f"quality {score_avgs[balanced_key]['overall']:.1f}/10. "
                f"Best quality-to-cost ratio."
            )
            lines.append("")

        if premium_pick:
            lines.append(
                f"**Premium:** {premium_pick[1].get('display_name', premium_key)} — "
                f"{_fmt_cost(premium_pick[1]['avg_cost'])}/convo, "
                f"quality {premium_pick[2]['overall']:.1f}/10. "
                f"Highest quality for users who expect the best experience."
            )
    else:
        lines.append("Quality scores not available. Run the judge first for full recommendations.")
        lines.append("")
        lines.append(f"**Cheapest:** {sorted_by_cost[0][1]['display_name']} at {_fmt_cost(sorted_by_cost[0][1]['avg_cost'])}/conversation")
        lines.append(f"**Most expensive:** {sorted_by_cost[-1][1]['display_name']} at {_fmt_cost(sorted_by_cost[-1][1]['avg_cost'])}/conversation")

    return "\n".join(lines)


def _conversation_logs(results: list[dict]) -> str:
    lines = ["## Appendix: Conversation Logs"]

    for r in results:
        lines.append(f"\n<details>")
        lines.append(f"<summary><strong>{r['display_name']} — {r['scenario']}</strong> ({_fmt_cost(r['total_cost_usd'])})</summary>\n")

        for i, turn in enumerate(r["turns"]):
            lines.append(f"**Turn {i + 1}**\n")
            lines.append(f"> **User:** {turn['user_message']}\n")
            lines.append(f"**ALMA:** {turn['assistant_response']}\n")
            lines.append(f"*Tokens: {turn['input_tokens']} in / {turn['output_tokens']} out | Latency: {turn['latency_ms']:.0f}ms*\n")

        lines.append("</details>")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="ALMA Report Generator")
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to a test run directory",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (default: <run-dir>/report.md)",
    )
    parser.add_argument(
        "--conversations-per-day",
        type=int,
        default=None,
        help="Conversations per user per day for projections (default: from config)",
    )

    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    if not run_dir.exists():
        print(f"Error: {run_dir} not found")
        sys.exit(1)

    defaults = load_defaults()
    convos_per_day = args.conversations_per_day or defaults["conversations_per_user_per_day"]

    report = generate_report(run_dir, convos_per_day)

    output_path = Path(args.output) if args.output else run_dir / "report.md"
    output_path.write_text(report)
    print(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
