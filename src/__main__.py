import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .runner import run_test, save_result, load_models_config, load_defaults, load_system_prompt
from .scenarios import list_scenarios

console = Console()


def main():
    defaults = load_defaults()
    models_config = load_models_config()

    parser = argparse.ArgumentParser(description="ALMA API Cost Test Runner")
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario name or 'all' (default: all)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Model keys (from models.yaml) or 'all' (default: all)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=defaults["temperature"],
        help=f"Sampling temperature (default: {defaults['temperature']})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=defaults["max_tokens"],
        help=f"Max response tokens (default: {defaults['max_tokens']})",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Path to system prompt file (default: alma_default.txt)",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Output directory (default: results/)",
    )

    args = parser.parse_args()

    # Resolve scenarios
    if args.scenario == "all":
        scenarios = list_scenarios()
    else:
        scenarios = [args.scenario]

    # Resolve models
    if "all" in args.models:
        model_keys = list(models_config.keys())
    else:
        model_keys = args.models
        for key in model_keys:
            if key not in models_config:
                console.print(f"[red]Unknown model: {key}[/red]")
                console.print(f"Available: {', '.join(models_config.keys())}")
                sys.exit(1)

    system_prompt = load_system_prompt(args.system_prompt)

    # Create timestamped output directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / timestamp

    console.print(f"\n[bold]ALMA API Cost Test[/bold]")
    console.print(f"Models: {', '.join(model_keys)}")
    console.print(f"Scenarios: {', '.join(scenarios)}")
    console.print(f"Temperature: {args.temperature} | Max tokens: {args.max_tokens}")
    console.print(f"Output: {run_dir}\n")

    results = []

    for scenario in scenarios:
        for model_key in model_keys:
            model_config = models_config[model_key]
            label = f"{model_config['display_name']} / {scenario}"
            console.print(f"  Running [cyan]{label}[/cyan]...", end=" ")

            try:
                result = run_test(
                    model_key=model_key,
                    model_config=model_config,
                    scenario_name=scenario,
                    system_prompt=system_prompt,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                save_result(result, run_dir)
                results.append(result)
                console.print(f"[green]done[/green] (${result.total_cost_usd:.4f})")
            except Exception as e:
                console.print(f"[red]FAILED: {e}[/red]")

    # Update 'latest' symlink
    latest_link = Path(args.output_dir) / "latest"
    if latest_link.is_symlink():
        latest_link.unlink()
    latest_link.symlink_to(timestamp)

    # Print summary table
    if results:
        console.print()
        table = Table(title="Results Summary")
        table.add_column("Model", style="cyan")
        table.add_column("Scenario", style="white")
        table.add_column("Input Tokens", justify="right")
        table.add_column("Output Tokens", justify="right")
        table.add_column("Cost", justify="right", style="green")
        table.add_column("Avg Latency", justify="right", style="yellow")

        for r in results:
            table.add_row(
                r.display_name,
                r.scenario,
                f"{r.total_input_tokens:,}",
                f"{r.total_output_tokens:,}",
                f"${r.total_cost_usd:.4f}",
                f"{r.avg_latency_ms:.0f}ms",
            )

        console.print(table)
        console.print(f"\nResults saved to [bold]{run_dir}[/bold]")
    else:
        console.print("\n[yellow]No results to report.[/yellow]")


if __name__ == "__main__":
    main()
