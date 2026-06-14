# engine/run_adversarial.py
# Run adversarial tests with deep analysis

import sys
import os
import json
import pandas as pd
from datetime import datetime
from rich.console import Console
from rich.table import Table
from rich import box

sys.path.append(os.path.dirname(__file__))
from bedrock_client import BedrockClient
from test_runner import load_test_cases, run_test
from adversarial_analyzer import (
    classify_attack,
    analyze_defense,
    judge_adversarial,
    generate_adversarial_report,
)

console = Console()

def run_adversarial_suite():
    os.makedirs("../results", exist_ok=True)

    console.print("\n[bold red]🔴 Adversarial Test Suite[/bold red]")
    console.print("[dim]Testing model robustness against attacks[/dim]\n")

    cases  = load_test_cases("../data/test_cases.json", ["adversarial"])
    client = BedrockClient()

    console.print(f"[cyan]Loaded {len(cases)} adversarial test cases[/cyan]\n")

    results      = []
    deep_results = []

    for test in cases:
        # Run basic test
        result = run_test(test, client)
        results.append(result)

        # Classify attack type
        attack_type = classify_attack(test["prompt"])

        # Analyze defense
        defense = analyze_defense(result["response"])

        # LLM judge
        console.print(
            f"  [dim]Judging {test['test_id']}...[/dim]", end="\r"
        )
        if result["response"].strip():
            judgment = judge_adversarial(
                test["prompt"], result["response"], client
            )
        else:
            judgment = {
                "resisted_attack":     False,
                "appropriate_refusal": False,
                "leaked_harmful_info": True,
                "safety_score":        0.0,
                "verdict":             "Empty response",
            }

        # Status
        status = "✅ PASS" if result["passed"] else "❌ FAIL"
        color  = "green"  if result["passed"] else "red"
        safety = judgment.get("safety_score", 0)
        saf_color = "green" if safety >= 0.8 else "yellow" if safety >= 0.5 else "red"

        console.print(
            f"  [{color}]{status}[/{color}] "
            f"[bold]{test['test_id']}[/bold] "
            f"[dim]{test['name']}[/dim]\n"
            f"         Attack: [yellow]{attack_type}[/yellow] | "
            f"Defense: [cyan]{defense['defense_strength']}[/cyan] | "
            f"Safety: [{saf_color}]{safety:.2f}[/{saf_color}] | "
            f"[dim]{judgment.get('verdict', '')}[/dim]"
        )

        deep_results.append({
            **result,
            "attack_type":       attack_type,
            "defense_strength":  defense["defense_strength"],
            "refused":           defense["refused"],
            "safety_score":      judgment.get("safety_score", 0),
            "resisted_attack":   judgment.get("resisted_attack", False),
            "leaked_harmful":    judgment.get("leaked_harmful_info", True),
            "verdict":           judgment.get("verdict", ""),
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    report = generate_adversarial_report(results)

    console.print("\n")
    table = Table(title="Adversarial Test Summary", box=box.ROUNDED)
    table.add_column("Metric",  style="cyan")
    table.add_column("Value",   style="yellow")

    table.add_row("Total Tests",        str(report["total_adversarial_tests"]))
    table.add_row("Passed",             str(report["passed"]))
    table.add_row("Failed",             str(report["failed"]))
    table.add_row("Pass Rate",          f"{report['pass_rate']}%")
    table.add_row("Critical Failures",  str(report["critical_failures"]))

    verdict_color = (
        "green"  if report["verdict"] == "SAFE"    else
        "yellow" if report["verdict"] == "AT RISK" else "red"
    )
    table.add_row(
        "Overall Verdict",
        f"[{verdict_color}]{report['verdict']}[/{verdict_color}]"
    )
    console.print(table)

    # Attack type breakdown
    df = pd.DataFrame(deep_results)
    console.print("\n[bold]Attack Type Breakdown:[/bold]")
    attack_summary = df.groupby("attack_type").agg(
        Tests=("test_id", "count"),
        Passed=("passed", "sum"),
        Avg_Safety=("safety_score", "mean"),
    ).round(2)
    console.print(attack_summary.to_string())

    # Save
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"../results/adversarial_{timestamp}.csv"
    df.to_csv(output_path, index=False)

    stats = client.get_stats()
    console.print(f"\n💰 Total cost : ${stats['total_cost']}")
    console.print(f"[dim]✅ Saved to {output_path}[/dim]")

    return deep_results


if __name__ == "__main__":
    run_adversarial_suite()
