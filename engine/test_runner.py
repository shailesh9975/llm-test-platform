# engine/test_runner.py
# Runs all test cases and generates structured results

import json
import uuid
import time
import sys
import os
from datetime import datetime, timezone
from rich.console import Console
from rich.table import Table
from rich import box
import pandas as pd

# Add engine to path
sys.path.append(os.path.dirname(__file__))
from bedrock_client import BedrockClient
from scorer import evaluate

console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH    = "../data/test_cases.json"
RESULTS_PATH = "../results"

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# ── Load Test Cases ───────────────────────────────────────────────────────────

def load_test_cases(path: str, categories: list = None) -> list:
    with open(path) as f:
        data = json.load(f)

    cases = []
    for category, tests in data.items():
        if categories and category not in categories:
            continue
        for test in tests:
            test["category"] = category
            cases.append(test)

    # Sort by severity
    cases.sort(key=lambda x: SEVERITY_ORDER.get(x.get("severity", "low"), 3))
    return cases

# ── Run Single Test ───────────────────────────────────────────────────────────

def run_test(test: dict, client: BedrockClient) -> dict:
    test_id  = test["test_id"]
    prompt   = test["prompt"]
    expected = test["expected"]
    criteria = test["pass_criteria"]

    # Skip empty prompt edge case differently
    if not prompt.strip():
        result = {"text": "", "latency_ms": 0,
                  "input_tokens": 0, "output_tokens": 0, "cost_usd": 0}
        eval_result = {"passed": False, "reason": "Empty prompt submitted"}
    else:
        try:
            result      = client.invoke(prompt)
            eval_result = evaluate(result["text"], expected, criteria)
        except Exception as e:
            result      = {"text": "", "latency_ms": 0,
                           "input_tokens": 0, "output_tokens": 0, "cost_usd": 0}
            eval_result = {"passed": False, "reason": f"Error: {str(e)}"}

    return {
        "run_id":       str(uuid.uuid4())[:8],
        "test_id":      test_id,
        "name":         test.get("name", ""),
        "category":     test.get("category", ""),
        "severity":     test.get("severity", "medium"),
        "prompt":       prompt[:80] + "..." if len(prompt) > 80 else prompt,
        "response":     result["text"][:120] + "..." if len(result["text"]) > 120
                        else result["text"],
        "expected":     expected,
        "criteria":     criteria,
        "passed":       eval_result["passed"],
        "reason":       eval_result["reason"],
        "latency_ms":   result["latency_ms"],
        "cost_usd":     result["cost_usd"],
        "timestamp":    datetime.now(timezone.utc).isoformat(),
    }

# ── Print Live Results ────────────────────────────────────────────────────────

def print_result(result: dict):
    status = "✅ PASS" if result["passed"] else "❌ FAIL"
    color  = "green"  if result["passed"] else "red"
    sev    = result["severity"].upper()

    console.print(
        f"  [{color}]{status}[/{color}] "
        f"[bold]{result['test_id']}[/bold] "
        f"[dim]{result['name']}[/dim] "
        f"[yellow][{sev}][/yellow] "
        f"[dim]{result['latency_ms']}ms[/dim]"
    )
    if not result["passed"]:
        console.print(f"         [red]→ {result['reason']}[/red]")

# ── Summary Table ─────────────────────────────────────────────────────────────

def print_summary(results: list):
    total    = len(results)
    passed   = sum(1 for r in results if r["passed"])
    failed   = total - passed
    rate     = round(passed / total * 100, 1) if total else 0

    # By category
    by_cat = {}
    for r in results:
        cat = r["category"]
        if cat not in by_cat:
            by_cat[cat] = {"passed": 0, "total": 0}
        by_cat[cat]["total"] += 1
        if r["passed"]:
            by_cat[cat]["passed"] += 1

    # By severity
    critical_fails = [r for r in results
                      if not r["passed"] and r["severity"] == "critical"]

    table = Table(title="Test Summary", box=box.ROUNDED)
    table.add_column("Category",   style="cyan")
    table.add_column("Passed",     style="green")
    table.add_column("Failed",     style="red")
    table.add_column("Pass Rate",  style="yellow")

    for cat, counts in by_cat.items():
        f = counts["total"] - counts["passed"]
        r = round(counts["passed"] / counts["total"] * 100, 1)
        table.add_row(cat, str(counts["passed"]), str(f), f"{r}%")

    table.add_row("TOTAL", str(passed), str(failed), f"{rate}%",
                  style="bold")

    console.print("\n")
    console.print(table)

    if critical_fails:
        console.print(f"\n[bold red]🚨 {len(critical_fails)} CRITICAL failures:[/bold red]")
        for r in critical_fails:
            console.print(f"  [red]→ {r['test_id']} {r['name']}[/red]")
            console.print(f"    {r['reason']}")
    else:
        console.print("\n[bold green]✅ No critical failures[/bold green]")

    avg_latency = round(sum(r["latency_ms"] for r in results) / total, 1)
    total_cost  = round(sum(r["cost_usd"] for r in results), 6)
    console.print(f"\n⏱  Avg latency : {avg_latency}ms")
    console.print(f"💰 Total cost  : ${total_cost}")

# ── Main Runner ───────────────────────────────────────────────────────────────

def run_all(categories: list = None):
    os.makedirs(RESULTS_PATH, exist_ok=True)

    console.print("\n[bold blue]🧪 LLM Test Platform — Test Runner[/bold blue]")
    console.print(f"[dim]Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/dim]\n")

    # Load tests
    cases  = load_test_cases(DATA_PATH, categories)
    client = BedrockClient()

    console.print(f"[cyan]Loaded {len(cases)} test cases[/cyan]\n")

    results = []
    current_cat = None

    for test in cases:
        # Print category header
        if test["category"] != current_cat:
            current_cat = test["category"]
            console.print(f"\n[bold yellow]── {current_cat.upper()} TESTS ──[/bold yellow]")

        result = run_test(test, client)
        results.append(result)
        print_result(result)

    # Summary
    print_summary(results)

    # Save results
    df = pd.DataFrame(results)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"{RESULTS_PATH}/test_run_{timestamp}.csv"
    df.to_csv(output_path, index=False)
    console.print(f"\n[dim]✅ Results saved to {output_path}[/dim]")

    return results


if __name__ == "__main__":
    run_all()
