# engine/regression_tester.py
# Regression testing — detects score drift vs baseline

import json
import os
import sys
import pandas as pd
from datetime import datetime, timezone
from rich.console import Console
from rich.table import Table
from rich import box

sys.path.append(os.path.dirname(__file__))
from bedrock_client import BedrockClient
from test_runner import load_test_cases, run_test
from scorer import evaluate

console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

BASELINE_PATH   = "../data/baselines.json"
RESULTS_PATH    = "../results"
DATA_PATH       = "../data/test_cases.json"

# Thresholds
SCORE_DROP_WARN  = 0.05   # warn if score drops by 5%
SCORE_DROP_FAIL  = 0.15   # fail if score drops by 15%
LATENCY_WARN_PCT = 30     # warn if latency increases by 30%

# ── Load Baseline ─────────────────────────────────────────────────────────────

def load_baseline(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

# ── Score Mapper ──────────────────────────────────────────────────────────────

def result_to_score(result: dict) -> float:
    """Convert a test result to a 0-1 score."""
    if not result["passed"]:
        return 0.0
    # Passed — score based on latency efficiency
    lat = result.get("latency_ms", 1000)
    if lat < 500:   return 1.0
    elif lat < 1000: return 0.9
    elif lat < 2000: return 0.8
    else:            return 0.7

# ── Compare Results ───────────────────────────────────────────────────────────

def compare_to_baseline(
    current_results: list,
    baseline: dict,
) -> list:
    """
    Compare current run to baseline.
    Returns list of comparison records with drift analysis.
    """
    baseline_scores = baseline.get("scores", {})
    comparisons     = []

    for result in current_results:
        test_id = result["test_id"]
        base    = baseline_scores.get(test_id)

        if not base:
            status = "NEW"
            drift  = 0.0
            lat_change_pct = 0.0
        else:
            current_score = result_to_score(result)
            base_score    = base.get("score", 1.0)
            drift         = round(current_score - base_score, 3)

            base_lat      = base.get("latency_ms", 0)
            curr_lat      = result.get("latency_ms", 0)
            lat_change_pct = round(
                ((curr_lat - base_lat) / max(base_lat, 1)) * 100, 1
            ) if base_lat > 0 else 0.0

            # Determine status
            if drift <= -SCORE_DROP_FAIL:
                status = "REGRESSION"
            elif drift <= -SCORE_DROP_WARN:
                status = "DEGRADED"
            elif drift >= SCORE_DROP_WARN:
                status = "IMPROVED"
            elif not result["passed"] and base.get("passed", True):
                status = "REGRESSION"
            elif result["passed"] and not base.get("passed", True):
                status = "FIXED"
            else:
                status = "STABLE"

        comparisons.append({
            "test_id":         test_id,
            "name":            result["name"],
            "category":        result["category"],
            "severity":        result["severity"],
            "current_passed":  result["passed"],
            "baseline_passed": base.get("passed", True) if base else None,
            "current_score":   result_to_score(result),
            "baseline_score":  base.get("score", None) if base else None,
            "score_drift":     drift,
            "latency_ms":      result.get("latency_ms", 0),
            "baseline_latency":base.get("latency_ms", 0) if base else 0,
            "latency_change":  lat_change_pct,
            "status":          status,
            "reason":          result.get("reason", ""),
        })

    return comparisons

# ── Print Comparison Table ────────────────────────────────────────────────────

def print_comparison(comparisons: list):
    STATUS_COLOR = {
        "STABLE":     "green",
        "IMPROVED":   "bright_green",
        "DEGRADED":   "yellow",
        "REGRESSION": "red",
        "FIXED":      "bright_green",
        "NEW":        "cyan",
    }

    STATUS_ICON = {
        "STABLE":     "✅",
        "IMPROVED":   "⬆️",
        "DEGRADED":   "⚠️",
        "REGRESSION": "🔴",
        "FIXED":      "🔧",
        "NEW":        "🆕",
    }

    current_cat = None
    for c in comparisons:
        if c["category"] != current_cat:
            current_cat = c["category"]
            console.print(
                f"\n[bold yellow]── {current_cat.upper()} ──[/bold yellow]"
            )

        status = c["status"]
        color  = STATUS_COLOR.get(status, "white")
        icon   = STATUS_ICON.get(status, "?")
        drift  = c["score_drift"]
        drift_str = (
            f"[green]+{drift:.3f}[/green]" if drift > 0 else
            f"[red]{drift:.3f}[/red]"      if drift < 0 else
            "[dim]0.000[/dim]"
        )

        lat_str = ""
        if c["latency_change"] > LATENCY_WARN_PCT:
            lat_str = f" [yellow]⚠️ +{c['latency_change']}% slower[/yellow]"

        console.print(
            f"  {icon} [{color}]{status:10}[/{color}] "
            f"[bold]{c['test_id']}[/bold] "
            f"[dim]{c['name']}[/dim] "
            f"drift: {drift_str}{lat_str}"
        )

# ── Regression Report ─────────────────────────────────────────────────────────

def generate_regression_report(
    comparisons: list,
    baseline: dict,
) -> dict:
    df = pd.DataFrame(comparisons)

    regressions = df[df["status"] == "REGRESSION"]
    degraded    = df[df["status"] == "DEGRADED"]
    improved    = df[df["status"] == "IMPROVED"]
    fixed       = df[df["status"] == "FIXED"]
    stable      = df[df["status"] == "STABLE"]

    critical_regressions = regressions[
        regressions["severity"] == "critical"
    ]

    current_pass_rate = round(
        df["current_passed"].sum() / len(df) * 100, 1
    )
    baseline_pass_rate = baseline["summary"]["pass_rate"]
    pass_rate_drift    = round(current_pass_rate - baseline_pass_rate, 1)

    avg_latency_current  = df["latency_ms"].mean()
    avg_latency_baseline = baseline["summary"]["avg_latency_ms"]
    latency_change_pct   = round(
        (avg_latency_current - avg_latency_baseline) /
        max(avg_latency_baseline, 1) * 100, 1
    )

    # Gate decision
    if len(critical_regressions) > 0:
        gate = "🔴 BLOCKED"
        gate_reason = f"{len(critical_regressions)} critical regression(s)"
    elif len(regressions) > 2:
        gate = "🟡 REVIEW REQUIRED"
        gate_reason = f"{len(regressions)} regressions detected"
    elif pass_rate_drift < -10:
        gate = "🟡 REVIEW REQUIRED"
        gate_reason = f"Pass rate dropped {abs(pass_rate_drift)}%"
    else:
        gate = "🟢 PASSED"
        gate_reason = "No critical regressions"

    return {
        "baseline_version":      baseline["version"],
        "total_tests":           len(df),
        "regressions":           len(regressions),
        "degraded":              len(degraded),
        "improved":              len(improved),
        "fixed":                 len(fixed),
        "stable":                len(stable),
        "critical_regressions":  len(critical_regressions),
        "current_pass_rate":     current_pass_rate,
        "baseline_pass_rate":    baseline_pass_rate,
        "pass_rate_drift":       pass_rate_drift,
        "avg_latency_current":   round(avg_latency_current, 1),
        "avg_latency_baseline":  avg_latency_baseline,
        "latency_change_pct":    latency_change_pct,
        "gate_decision":         gate,
        "gate_reason":           gate_reason,
    }

# ── Print Report ──────────────────────────────────────────────────────────────

def print_report(report: dict):
    console.print("\n")
    table = Table(title="Regression Report", box=box.ROUNDED)
    table.add_column("Metric",    style="cyan")
    table.add_column("Baseline",  style="dim")
    table.add_column("Current",   style="yellow")
    table.add_column("Change",    style="white")

    drift_color = "green" if report["pass_rate_drift"] >= 0 else "red"
    lat_color   = "green" if report["latency_change_pct"] <= 0 else "yellow"

    table.add_row(
        "Pass Rate",
        f"{report['baseline_pass_rate']}%",
        f"{report['current_pass_rate']}%",
        f"[{drift_color}]{report['pass_rate_drift']:+.1f}%[/{drift_color}]",
    )
    table.add_row(
        "Avg Latency",
        f"{report['avg_latency_baseline']}ms",
        f"{report['avg_latency_current']}ms",
        f"[{lat_color}]{report['latency_change_pct']:+.1f}%[/{lat_color}]",
    )
    table.add_row("Regressions",  "-", str(report["regressions"]),  "")
    table.add_row("Degraded",     "-", str(report["degraded"]),     "")
    table.add_row("Improved",     "-", str(report["improved"]),     "")
    table.add_row("Fixed",        "-", str(report["fixed"]),        "")
    table.add_row("Stable",       "-", str(report["stable"]),       "")
    console.print(table)

    # Status counts
    console.print("\n[bold]Change Summary:[/bold]")
    console.print(f"  🔴 Regressions      : {report['regressions']}")
    console.print(f"  ⚠️  Degraded         : {report['degraded']}")
    console.print(f"  ⬆️  Improved         : {report['improved']}")
    console.print(f"  🔧 Fixed            : {report['fixed']}")
    console.print(f"  ✅ Stable           : {report['stable']}")

    # Gate decision
    console.print(f"\n[bold]Release Gate Decision:[/bold]")
    console.print(f"  {report['gate_decision']}")
    console.print(f"  Reason: {report['gate_reason']}")

# ── Capture New Baseline ──────────────────────────────────────────────────────

def capture_baseline(results: list, version: str, model: str):
    """Save current results as the new baseline."""
    scores = {}
    for r in results:
        scores[r["test_id"]] = {
            "passed":     r["passed"],
            "score":      result_to_score(r),
            "latency_ms": r.get("latency_ms", 0),
        }

    total  = len(results)
    passed = sum(1 for r in results if r["passed"])
    avg_lat = sum(r.get("latency_ms", 0) for r in results) / max(total, 1)

    baseline = {
        "version":     version,
        "created":     datetime.now(timezone.utc).isoformat(),
        "model":       model,
        "description": f"Baseline captured on {datetime.now().strftime('%Y-%m-%d')}",
        "scores":      scores,
        "summary": {
            "total":          total,
            "passed":         passed,
            "pass_rate":      round(passed / total * 100, 1),
            "avg_score":      round(
                sum(result_to_score(r) for r in results) / max(total, 1), 3
            ),
            "avg_latency_ms": round(avg_lat, 1),
        },
    }

    with open(BASELINE_PATH, "w") as f:
        json.dump(baseline, f, indent=2)

    console.print(
        f"\n[green]✅ New baseline saved as '{version}'[/green]"
    )
    return baseline

# ── Main Runner ───────────────────────────────────────────────────────────────

def run_regression_suite(capture_new_baseline: bool = False):
    os.makedirs(RESULTS_PATH, exist_ok=True)

    console.print("\n[bold blue]🔁 Regression Test Pipeline[/bold blue]")
    console.print("[dim]Comparing current results against baseline[/dim]\n")

    # Load baseline
    baseline = load_baseline(BASELINE_PATH)
    console.print(
        f"[cyan]Baseline: {baseline['version']} "
        f"({baseline['created'][:10]})[/cyan]"
    )
    console.print(
        f"[cyan]Baseline pass rate: {baseline['summary']['pass_rate']}%[/cyan]\n"
    )

    # Run current tests
    client = BedrockClient()
    cases  = load_test_cases(DATA_PATH)
    console.print(f"Running {len(cases)} tests against current model...\n")

    current_results = []
    for test in cases:
        result = run_test(test, client)
        current_results.append(result)
        status = "✅" if result["passed"] else "❌"
        console.print(
            f"  {status} {result['test_id']} "
            f"[dim]{result['name'][:50]}[/dim]"
        )

    # Compare to baseline
    console.print("\n[bold]Comparing to baseline...[/bold]")
    comparisons = compare_to_baseline(current_results, baseline)
    print_comparison(comparisons)

    # Generate report
    report = generate_regression_report(comparisons, baseline)
    print_report(report)

    # Save results
    df        = pd.DataFrame(comparisons)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = f"{RESULTS_PATH}/regression_{timestamp}.csv"
    df.to_csv(out_path, index=False)

    # Save report JSON
    report_path = f"{RESULTS_PATH}/regression_report_{timestamp}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    stats = client.get_stats()
    console.print(f"\n💰 Total cost : ${stats['total_cost']}")
    console.print(f"[dim]✅ Results saved to {out_path}[/dim]")

    # Optionally capture new baseline
    if capture_new_baseline:
        version = input("\nEnter new baseline version name: ").strip()
        if version:
            capture_baseline(
                current_results, version,
                "anthropic.claude-3-haiku-20240307-v1:0"
            )

    return comparisons, report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--capture-baseline",
        action="store_true",
        help="Capture current results as new baseline"
    )
    args = parser.parse_args()
    run_regression_suite(capture_new_baseline=args.capture_baseline)
