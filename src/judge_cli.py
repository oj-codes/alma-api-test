import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .judge import judge_run, save_judge_result

console = Console()


def main():
    parser = argparse.ArgumentParser(description="ALMA Quality Scorer (LLM-as-Judge)")
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to a test run directory (e.g., results/20250405_120000)",
    )

    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    if not run_dir.exists():
        console.print(f"[red]Run directory not found: {run_dir}[/red]")
        sys.exit(1)

    # Find all result JSON files (exclude score files)
    result_files = sorted(
        f for f in run_dir.glob("*.json")
        if not f.name.endswith("_scores.json")
    )

    if not result_files:
        console.print(f"[yellow]No result files found in {run_dir}[/yellow]")
        sys.exit(1)

    console.print(f"\n[bold]ALMA Quality Scorer[/bold]")
    console.print(f"Judge model: Claude Sonnet 4")
    console.print(f"Scoring {len(result_files)} result(s) in {run_dir}\n")

    all_results = []

    for result_file in result_files:
        with open(result_file) as f:
            run_data = json.load(f)

        label = f"{run_data['display_name']} / {run_data['scenario']}"
        console.print(f"  Scoring [cyan]{label}[/cyan]...", end=" ")

        try:
            judge_result = judge_run(run_data)
            save_judge_result(judge_result, run_dir)
            all_results.append(judge_result)
            cs = judge_result.conversation_score
            console.print(f"[green]done[/green] (overall: {cs.overall}/10)")
        except Exception as e:
            console.print(f"[red]FAILED: {e}[/red]")

    # Print summary table
    if all_results:
        console.print()
        table = Table(title="Quality Scores (Conversation Level)")
        table.add_column("Model", style="cyan")
        table.add_column("Scenario", style="white")
        table.add_column("Empathy", justify="center")
        table.add_column("Natural", justify="center")
        table.add_column("Helpful", justify="center")
        table.add_column("Engage", justify="center")
        table.add_column("Overall", justify="center", style="bold")

        for r in all_results:
            cs = r.conversation_score
            table.add_row(
                r.model_key,
                r.scenario,
                str(cs.empathy),
                str(cs.naturalness),
                str(cs.helpfulness),
                str(cs.engagement),
                str(cs.overall),
            )

        console.print(table)


if __name__ == "__main__":
    main()
