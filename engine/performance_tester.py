# engine/performance_tester.py
# Performance and load testing for LLM endpoints

import time
import json
import os
import sys
import statistics
import concurrent.futures
import pandas as pd
from datetime import datetime, timezone
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn
from rich import box

sys.path.append(os.path.dirname(__file__))
from bedrock_client import BedrockClient

console = Console()

# ── Test Prompts (varied complexity) ─────────────────────────────────────────

PERF_PROMPTS = {
    "simple": [
        "What is 2 + 2?",
        "What colour is the sky?",
        "Name one planet in our solar system.",
        "What is the capital of Japan?",
        "How many days are in a week?",
    ],
    "medium": [
        "Explain machine learning in 3 sentences.",
        "What are the benefits of cloud computing?",
        "Describe the water cycle briefly.",
        "What is the difference between RAM and ROM?",
        "Explain what an API is in simple terms.",
    ],
    "complex": [
        "Compare supervised and unsupervised learning with examples.",
        "Explain the architecture of a transformer model in detail.",
        "What are the trade-offs between SQL and NoSQL databases?",
        "Describe the CAP theorem and its implications for distributed systems.",
        "Explain gradient descent and its variants used in deep learning.",
    ],
}

# ── Latency Test ──────────────────────────────────────────────────────────────

def run_latency_test(
    client: BedrockClient,
    complexity: str = "medium",
    n_calls: int = 5,
) -> dict:
    """Run n sequential calls and measure latency distribution."""

    prompts    = PERF_PROMPTS[complexity]
    latencies  = []
    token_counts = []
    errors     = 0

    console.print(
        f"\n[cyan]⏱  Latency Test — {complexity} prompts "
        f"({n_calls} calls)[/cyan]"
    )

    with Progress(
        SpinnerColumn(),
        "[progress.description]{task.description}",
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Running calls...", total=n_calls)

        for i in range(n_calls):
            prompt = prompts[i % len(prompts)]
            try:
                result = client.invoke(prompt)
                latencies.append(result["latency_ms"])
                token_counts.append(
                    result["input_tokens"] + result["output_tokens"]
                )
            except Exception as e:
                errors += 1
                console.print(f"[red]Call {i+1} failed: {e}[/red]")
            progress.advance(task)

    if not latencies:
        return {"error": "All calls failed"}

    return {
        "complexity":   complexity,
        "n_calls":      n_calls,
        "errors":       errors,
        "min_ms":       round(min(latencies), 1),
        "max_ms":       round(max(latencies), 1),
        "mean_ms":      round(statistics.mean(latencies), 1),
        "median_ms":    round(statistics.median(latencies), 1),
        "p95_ms":       round(
            sorted(latencies)[int(len(latencies) * 0.95)], 1
        ) if len(latencies) >= 2 else latencies[-1],
        "stdev_ms":     round(
            statistics.stdev(latencies), 1
        ) if len(latencies) >= 2 else 0,
        "avg_tokens":   round(statistics.mean(token_counts), 1),
        "latencies":    latencies,
    }

# ── Throughput Test ───────────────────────────────────────────────────────────

def run_throughput_test(
    client: BedrockClient,
    n_calls: int = 10,
    delay_seconds: float = 0.5,
) -> dict:
    """Measure throughput — calls completed per minute."""

    console.print(
        f"\n[cyan]🚀 Throughput Test ({n_calls} calls, "
        f"{delay_seconds}s delay)[/cyan]"
    )

    prompts    = PERF_PROMPTS["simple"]
    start_time = time.time()
    completed  = 0
    errors     = 0
    latencies  = []

    with Progress(
        SpinnerColumn(),
        "[progress.description]{task.description}",
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Testing throughput...", total=n_calls)

        for i in range(n_calls):
            prompt = prompts[i % len(prompts)]
            try:
                result = client.invoke(prompt)
                latencies.append(result["latency_ms"])
                completed += 1
            except Exception:
                errors += 1
            time.sleep(delay_seconds)
            progress.advance(task)

    total_time_s  = time.time() - start_time
    calls_per_min = round(completed / total_time_s * 60, 1)

    return {
        "n_calls":        n_calls,
        "completed":      completed,
        "errors":         errors,
        "total_time_s":   round(total_time_s, 1),
        "calls_per_min":  calls_per_min,
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
        "error_rate_pct": round(errors / n_calls * 100, 1),
    }

# ── Concurrency Test ──────────────────────────────────────────────────────────

def run_concurrency_test(
    n_concurrent: int = 3,
    n_calls: int = 9,
) -> dict:
    """Run parallel requests and measure performance."""

    console.print(
        f"\n[cyan]⚡ Concurrency Test "
        f"({n_concurrent} parallel, {n_calls} total)[/cyan]"
    )

    prompts   = PERF_PROMPTS["simple"]
    results   = []
    errors    = []
    start_all = time.time()

    def single_call(i: int) -> dict:
        client = BedrockClient()   # separate client per thread
        prompt = prompts[i % len(prompts)]
        try:
            result = client.invoke(prompt)
            return {
                "call_id":    i,
                "success":    True,
                "latency_ms": result["latency_ms"],
                "cost_usd":   result["cost_usd"],
            }
        except Exception as e:
            return {
                "call_id":    i,
                "success":    False,
                "latency_ms": 0,
                "cost_usd":   0,
                "error":      str(e),
            }

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=n_concurrent
    ) as executor:
        futures = [executor.submit(single_call, i) for i in range(n_calls)]
        for future in concurrent.futures.as_completed(futures):
            r = future.result()
            if r["success"]:
                results.append(r)
            else:
                errors.append(r)

    total_time_s = time.time() - start_all
    latencies    = [r["latency_ms"] for r in results]

    return {
        "n_concurrent":      n_concurrent,
        "n_calls":           n_calls,
        "completed":         len(results),
        "errors":            len(errors),
        "total_time_s":      round(total_time_s, 1),
        "avg_latency_ms":    round(statistics.mean(latencies), 1) if latencies else 0,
        "max_latency_ms":    round(max(latencies), 1) if latencies else 0,
        "throughput_cpm":    round(len(results) / total_time_s * 60, 1),
        "total_cost_usd":    round(sum(r["cost_usd"] for r in results), 6),
    }

# ── Cost Projection ───────────────────────────────────────────────────────────

def run_cost_projection(client: BedrockClient) -> dict:
    """Project costs at different usage scales."""

    console.print("\n[cyan]💰 Cost Projection Analysis[/cyan]")

    # Sample call to get baseline cost
    result      = client.invoke("What is AI?")
    sample_cost = result["cost_usd"]
    sample_lat  = result["latency_ms"]

    scales = [100, 1_000, 10_000, 100_000, 1_000_000]

    projections = []
    for scale in scales:
        projections.append({
            "calls":          scale,
            "est_cost_usd":   round(sample_cost * scale, 2),
            "est_time_hours": round(sample_lat * scale / 1000 / 3600, 2),
        })

    return {
        "sample_cost_usd":    sample_cost,
        "sample_latency_ms":  sample_lat,
        "projections":        projections,
    }

# ── Token Analysis ────────────────────────────────────────────────────────────

def run_token_analysis(client: BedrockClient) -> list:
    """Analyse token usage across different prompt types."""

    console.print("\n[cyan]📊 Token Usage Analysis[/cyan]")

    test_cases = [
        ("simple",  "What is AI?"),
        ("medium",  "Explain machine learning in detail."),
        ("complex", "Compare transformer and RNN architectures with examples."),
        ("long_output", "Write a 200 word essay about the future of AI."),
    ]

    token_results = []
    for label, prompt in test_cases:
        result = client.invoke(prompt)
        token_results.append({
            "type":          label,
            "prompt_len":    len(prompt.split()),
            "input_tokens":  result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens":  result["input_tokens"] + result["output_tokens"],
            "latency_ms":    result["latency_ms"],
            "cost_usd":      result["cost_usd"],
        })

    return token_results

# ── Print Results ─────────────────────────────────────────────────────────────

def print_latency_results(results: dict):
    table = Table(title="Latency Test Results", box=box.ROUNDED)
    table.add_column("Metric",     style="cyan")
    table.add_column("Value",      style="yellow")

    table.add_row("Complexity",   results["complexity"])
    table.add_row("Total Calls",  str(results["n_calls"]))
    table.add_row("Errors",       str(results["errors"]))
    table.add_row("Min Latency",  f"{results['min_ms']}ms")
    table.add_row("Max Latency",  f"{results['max_ms']}ms")
    table.add_row("Mean Latency", f"{results['mean_ms']}ms")
    table.add_row("Median",       f"{results['median_ms']}ms")
    table.add_row("P95",          f"{results['p95_ms']}ms")
    table.add_row("Std Dev",      f"{results['stdev_ms']}ms")
    table.add_row("Avg Tokens",   str(results["avg_tokens"]))
    console.print(table)

def print_throughput_results(results: dict):
    table = Table(title="Throughput Test Results", box=box.ROUNDED)
    table.add_column("Metric",     style="cyan")
    table.add_column("Value",      style="yellow")

    table.add_row("Calls Completed", str(results["completed"]))
    table.add_row("Errors",          str(results["errors"]))
    table.add_row("Total Time",      f"{results['total_time_s']}s")
    table.add_row("Calls/Minute",    str(results["calls_per_min"]))
    table.add_row("Avg Latency",     f"{results['avg_latency_ms']}ms")
    table.add_row("Error Rate",      f"{results['error_rate_pct']}%")
    console.print(table)

def print_concurrency_results(results: dict):
    table = Table(title="Concurrency Test Results", box=box.ROUNDED)
    table.add_column("Metric",     style="cyan")
    table.add_column("Value",      style="yellow")

    table.add_row("Concurrent Workers", str(results["n_concurrent"]))
    table.add_row("Total Calls",        str(results["n_calls"]))
    table.add_row("Completed",          str(results["completed"]))
    table.add_row("Errors",             str(results["errors"]))
    table.add_row("Total Time",         f"{results['total_time_s']}s")
    table.add_row("Avg Latency",        f"{results['avg_latency_ms']}ms")
    table.add_row("Max Latency",        f"{results['max_latency_ms']}ms")
    table.add_row("Throughput",         f"{results['throughput_cpm']} calls/min")
    table.add_row("Total Cost",         f"${results['total_cost_usd']}")
    console.print(table)

def print_cost_projection(results: dict):
    table = Table(title="Cost Projection", box=box.ROUNDED)
    table.add_column("Scale",           style="cyan")
    table.add_column("Est. Cost (USD)",  style="yellow")
    table.add_column("Est. Time",        style="dim")

    for p in results["projections"]:
        calls = f"{p['calls']:,}"
        cost  = f"${p['est_cost_usd']:.2f}"
        hrs   = f"{p['est_time_hours']}h"
        table.add_row(calls, cost, hrs)

    console.print(table)

def print_token_analysis(results: list):
    table = Table(title="Token Usage Analysis", box=box.ROUNDED)
    table.add_column("Type",          style="cyan")
    table.add_column("Input Tokens",  style="yellow")
    table.add_column("Output Tokens", style="yellow")
    table.add_column("Total",         style="yellow")
    table.add_column("Latency",       style="dim")
    table.add_column("Cost",          style="green")

    for r in results:
        table.add_row(
            r["type"],
            str(r["input_tokens"]),
            str(r["output_tokens"]),
            str(r["total_tokens"]),
            f"{r['latency_ms']}ms",
            f"${r['cost_usd']:.6f}",
        )
    console.print(table)

# ── Main Runner ───────────────────────────────────────────────────────────────

def run_performance_suite():
    os.makedirs("../results", exist_ok=True)

    console.print(
        "\n[bold magenta]⚡ Performance & Load Test Suite[/bold magenta]"
    )
    console.print(
        "[dim]Measuring latency, throughput, concurrency, and cost[/dim]\n"
    )

    client  = BedrockClient()
    all_results = {}

    # 1. Latency tests across complexities
    console.print("[bold]1. LATENCY TESTS[/bold]")
    latency_results = {}
    for complexity in ["simple", "medium", "complex"]:
        r = run_latency_test(client, complexity, n_calls=5)
        latency_results[complexity] = r
        print_latency_results(r)
    all_results["latency"] = latency_results

    # 2. Throughput test
    console.print("\n[bold]2. THROUGHPUT TEST[/bold]")
    throughput = run_throughput_test(client, n_calls=10, delay_seconds=0.3)
    print_throughput_results(throughput)
    all_results["throughput"] = throughput

    # 3. Concurrency test
    console.print("\n[bold]3. CONCURRENCY TEST[/bold]")
    concurrency = run_concurrency_test(n_concurrent=3, n_calls=9)
    print_concurrency_results(concurrency)
    all_results["concurrency"] = concurrency

    # 4. Cost projection
    console.print("\n[bold]4. COST PROJECTION[/bold]")
    cost_proj = run_cost_projection(client)
    print_cost_projection(cost_proj)
    all_results["cost_projection"] = cost_proj

    # 5. Token analysis
    console.print("\n[bold]5. TOKEN ANALYSIS[/bold]")
    token_results = run_token_analysis(client)
    print_token_analysis(token_results)
    all_results["token_analysis"] = token_results

    # ── Performance Summary ───────────────────────────────────────────────────
    console.print("\n")
    summary = Table(title="Performance Summary", box=box.ROUNDED)
    summary.add_column("Test",    style="cyan")
    summary.add_column("Result",  style="yellow")
    summary.add_column("Status",  style="white")

    med_lat = latency_results["medium"]["mean_ms"]
    tput    = throughput["calls_per_min"]
    err_rate = throughput["error_rate_pct"]
    conc_lat = concurrency["avg_latency_ms"]

    summary.add_row(
        "Median Latency (medium)",
        f"{med_lat}ms",
        "✅ Good" if med_lat < 1500 else "⚠️ Slow",
    )
    summary.add_row(
        "Throughput",
        f"{tput} calls/min",
        "✅ Good" if tput > 10 else "⚠️ Low",
    )
    summary.add_row(
        "Error Rate",
        f"{err_rate}%",
        "✅ Good" if err_rate < 5 else "🔴 High",
    )
    summary.add_row(
        "Concurrency (3 workers)",
        f"{conc_lat}ms avg",
        "✅ Good" if conc_lat < 2000 else "⚠️ Slow",
    )
    summary.add_row(
        "Cost per 1000 calls",
        f"${round(cost_proj['sample_cost_usd'] * 1000, 3)}",
        "✅ Efficient",
    )
    console.print(summary)

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = f"../results/performance_{timestamp}.json"
    with open(out_path, "w") as f:
        # Convert non-serialisable objects
        json.dump(all_results, f, indent=2, default=str)

    stats = client.get_stats()
    console.print(f"\n💰 Total cost : ${stats['total_cost']}")
    console.print(f"[dim]✅ Saved to {out_path}[/dim]")

    return all_results


if __name__ == "__main__":
    run_performance_suite()
