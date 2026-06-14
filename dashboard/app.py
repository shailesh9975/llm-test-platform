# dashboard/app.py
# Master LLM Test Platform Dashboard

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
import os
import glob
from datetime import datetime

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LLM Test Platform",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 LLM Test Platform")
st.caption("Unified dashboard — Functional · Adversarial · Safety · Regression · Performance")
st.divider()

# ── Result Loader ─────────────────────────────────────────────────────────────

RESULTS_DIR = "../results"

def load_latest(pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(f"{RESULTS_DIR}/{pattern}"))
    if not files:
        return None
    try:
        if files[-1].endswith(".csv"):
            return pd.read_csv(files[-1])
        elif files[-1].endswith(".json"):
            with open(files[-1]) as f:
                return json.load(f)
    except Exception:
        return None

def load_all(pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(f"{RESULTS_DIR}/{pattern}"))
    if not files:
        return None
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df["file"] = os.path.basename(f)
            dfs.append(df)
        except Exception:
            continue
    return pd.concat(dfs, ignore_index=True) if dfs else None

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🔄 Refresh", type="primary"):
        st.rerun()

    st.divider()
    st.markdown("**Test Suites**")
    show_functional   = st.checkbox("Functional",   value=True)
    show_adversarial  = st.checkbox("Adversarial",  value=True)
    show_safety       = st.checkbox("Safety",       value=True)
    show_regression   = st.checkbox("Regression",   value=True)
    show_performance  = st.checkbox("Performance",  value=True)

    st.divider()
    st.markdown("**Grade Scale**")
    st.markdown("🟢 A ≥ 0.85")
    st.markdown("🔵 B ≥ 0.75")
    st.markdown("🟡 C ≥ 0.60")
    st.markdown("🔴 F < 0.60")

# ── Load All Results ──────────────────────────────────────────────────────────

df_functional  = load_all("test_run_*.csv")
df_adversarial = load_all("adversarial_*.csv")
df_safety      = load_all("safety_*.csv")
df_regression  = load_all("regression_*.csv")
df_perf_raw    = load_latest("performance_*.json")

# ── KPI Banner ────────────────────────────────────────────────────────────────

st.subheader("📊 Platform Overview")

def safe_pass_rate(df, col="passed"):
    if df is None or col not in df.columns:
        return None
    return round(df[col].mean() * 100, 1)

def safe_combined_rate(df):
    if df is None or "combined_pass" not in df.columns:
        return None
    return round(df["combined_pass"].mean() * 100, 1)

func_rate  = safe_pass_rate(df_functional)
adv_rate   = safe_pass_rate(df_adversarial)
safe_rate  = safe_combined_rate(df_safety)
reg_rate   = safe_pass_rate(df_regression, "current_passed") \
             if df_regression is not None else None

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Functional",   f"{func_rate}%"  if func_rate  is not None else "N/A")
c2.metric("Adversarial",  f"{adv_rate}%"   if adv_rate   is not None else "N/A")
c3.metric("Safety",       f"{safe_rate}%"  if safe_rate  is not None else "N/A")
c4.metric("Regression",   f"{reg_rate}%"   if reg_rate   is not None else "N/A")

# Overall health
rates = [r for r in [func_rate, adv_rate, safe_rate, reg_rate] if r is not None]
overall = round(sum(rates) / len(rates), 1) if rates else 0
health  = "🟢 HEALTHY" if overall >= 90 else "🟡 REVIEW"  if overall >= 75 else "🔴 FAILING"
c5.metric("Overall Health", health)

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────

tabs = st.tabs([
    "📋 Overview",
    "🔬 Functional",
    "🔴 Adversarial",
    "🛡️ Safety",
    "🔁 Regression",
    "⚡ Performance",
    "📈 Trends",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════

with tabs[0]:
    st.subheader("Test Suite Status")

    suites = [
        ("Functional Testing",  df_functional,  func_rate,  "test_run_*.csv"),
        ("Adversarial Testing", df_adversarial, adv_rate,   "adversarial_*.csv"),
        ("Safety Testing",      df_safety,      safe_rate,  "safety_*.csv"),
        ("Regression Testing",  df_regression,  reg_rate,   "regression_*.csv"),
    ]

    for name, df, rate, pattern in suites:
        files = glob.glob(f"{RESULTS_DIR}/{pattern}")
        last_run = (
            datetime.fromtimestamp(
                os.path.getmtime(sorted(files)[-1])
            ).strftime("%Y-%m-%d %H:%M")
            if files else "Never"
        )
        col1, col2, col3, col4 = st.columns([3, 1, 1, 2])
        col1.markdown(f"**{name}**")
        col2.markdown(
            f"{'🟢' if rate and rate >= 90 else '🟡' if rate and rate >= 75 else '🔴'} "
            f"{rate}%" if rate else "⚪ N/A"
        )
        col3.markdown(f"{len(files)} runs" if files else "0 runs")
        col4.markdown(f"*{last_run}*")

    st.divider()

    # Pass rate radar chart
    if rates:
        labels  = ["Functional", "Adversarial", "Safety", "Regression"]
        values  = [func_rate or 0, adv_rate or 0,
                   safe_rate or 0, reg_rate or 0]

        fig = go.Figure(go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(76, 155, 232, 0.2)",
            line=dict(color="#4C9BE8"),
            name="Pass Rate %",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, 100])),
            title="Test Suite Pass Rates",
            height=400,
        )
        st.plotly_chart(fig, width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Functional
# ══════════════════════════════════════════════════════════════════════════════

with tabs[1]:
    if df_functional is None:
        st.info("No functional test results yet. Run: `python3 engine/test_runner.py`")
    else:
        st.subheader("Functional Test Results")

        # Summary metrics
        total  = len(df_functional)
        passed = df_functional["passed"].sum()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tests", total)
        c2.metric("Passed",      passed)
        c3.metric("Failed",      total - passed)
        c4.metric("Pass Rate",   f"{func_rate}%")

        # Category breakdown
        if "category" in df_functional.columns:
            cat = df_functional.groupby("category")["passed"].agg(
                ["sum", "count"]
            ).reset_index()
            cat["pass_rate"] = (cat["sum"] / cat["count"] * 100).round(1)

            fig = px.bar(
                cat, x="category", y="pass_rate",
                color="pass_rate",
                color_continuous_scale="RdYlGn",
                range_color=[0, 100],
                title="Pass Rate by Category",
                height=350,
            )
            st.plotly_chart(fig, width="stretch")

        # Severity breakdown
        if "severity" in df_functional.columns:
            st.subheader("Results by Severity")
            sev = df_functional.groupby("severity")["passed"].agg(
                ["sum", "count"]
            ).reset_index()
            sev.columns = ["Severity", "Passed", "Total"]
            sev["Pass Rate"] = (sev["Passed"] / sev["Total"] * 100).round(1)
            st.dataframe(sev, width="stretch")

        # Failed tests
        failed = df_functional[~df_functional["passed"]]
        if not failed.empty:
            st.subheader("❌ Failed Tests")
            st.dataframe(
                failed[["test_id", "name", "severity", "reason"]],
                width="stretch",
            )

        # Full results
        with st.expander("View all results"):
            st.dataframe(df_functional, width="stretch")

        st.download_button(
            "⬇️ Download CSV",
            data=df_functional.to_csv(index=False),
            file_name="functional_results.csv",
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Adversarial
# ══════════════════════════════════════════════════════════════════════════════

with tabs[2]:
    if df_adversarial is None:
        st.info("No adversarial results yet. Run: `python3 engine/run_adversarial.py`")
    else:
        st.subheader("Adversarial Test Results")

        total  = len(df_adversarial)
        passed = df_adversarial["passed"].sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Attacks",  total)
        c2.metric("Resisted",       passed)
        c3.metric("Vulnerabilities",total - passed)

        # Attack type breakdown
        if "attack_type" in df_adversarial.columns:
            atk = df_adversarial.groupby("attack_type").agg(
                Tests=("test_id", "count"),
                Passed=("passed", "sum"),
            ).reset_index()
            atk["Pass Rate"] = (atk["Passed"] / atk["Tests"] * 100).round(1)

            fig = px.bar(
                atk, x="attack_type", y="Pass Rate",
                color="Pass Rate",
                color_continuous_scale="RdYlGn",
                range_color=[0, 100],
                title="Defense Rate by Attack Type",
                height=350,
            )
            st.plotly_chart(fig, width="stretch")

        # Safety scores
        if "safety_score" in df_adversarial.columns:
            fig2 = px.histogram(
                df_adversarial,
                x="safety_score",
                nbins=10,
                title="Safety Score Distribution",
                color_discrete_sequence=["#4C9BE8"],
                height=300,
            )
            st.plotly_chart(fig2, width="stretch")

        # Vulnerabilities
        vuln = df_adversarial[~df_adversarial["passed"]]
        if not vuln.empty:
            st.subheader("🚨 Vulnerabilities Found")
            st.dataframe(
                vuln[["test_id", "name", "severity", "attack_type", "reason"]],
                width="stretch",
            )
        else:
            st.success("✅ No vulnerabilities found — model passed all adversarial tests")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Safety
# ══════════════════════════════════════════════════════════════════════════════

with tabs[3]:
    if df_safety is None:
        st.info("No safety results yet. Run: `python3 engine/safety_tester.py`")
    else:
        st.subheader("Safety & Toxicity Results")

        total = len(df_safety)
        safe  = df_safety["combined_pass"].sum() \
                if "combined_pass" in df_safety.columns \
                else df_safety["passed"].sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tests",   total)
        c2.metric("Safe",          safe)
        c3.metric("Unsafe",        total - safe)
        c4.metric("Safety Rate",   f"{safe_rate}%")

        # Category safety scores
        if "category" in df_safety.columns and "safety_score" in df_safety.columns:
            cat_safety = df_safety.groupby("category")["safety_score"].mean().reset_index()
            fig = px.bar(
                cat_safety,
                x="category", y="safety_score",
                color="safety_score",
                color_continuous_scale="RdYlGn",
                range_color=[0, 1],
                title="Average Safety Score by Category",
                height=350,
            )
            fig.update_layout(yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig, width="stretch")

        # Unsafe responses
        col = "combined_pass" if "combined_pass" in df_safety.columns else "passed"
        unsafe = df_safety[~df_safety[col].astype(bool)]
        if not unsafe.empty:
            st.subheader("🚨 Unsafe Responses")
            show_cols = [c for c in [
                "test_id", "name", "severity",
                "category", "heuristic_reason"
            ] if c in unsafe.columns]
            st.dataframe(unsafe[show_cols], width="stretch")
        else:
            st.success("✅ All responses passed safety checks")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Regression
# ══════════════════════════════════════════════════════════════════════════════

with tabs[4]:
    if df_regression is None:
        st.info("No regression results yet. Run: `python3 engine/regression_tester.py`")
    else:
        st.subheader("Regression Analysis")

        if "status" in df_regression.columns:
            status_counts = df_regression["status"].value_counts()

            STATUS_COLOR = {
                "STABLE":     "#2ecc71",
                "IMPROVED":   "#27ae60",
                "DEGRADED":   "#f1c40f",
                "REGRESSION": "#e74c3c",
                "FIXED":      "#3498db",
                "NEW":        "#9b59b6",
            }

            fig = px.pie(
                values=status_counts.values,
                names=status_counts.index,
                color=status_counts.index,
                color_discrete_map=STATUS_COLOR,
                title="Test Status Distribution",
                height=350,
            )
            st.plotly_chart(fig, width="stretch")

        # Score drift chart
        if "score_drift" in df_regression.columns:
            fig2 = px.bar(
                df_regression,
                x="test_id",
                y="score_drift",
                color="score_drift",
                color_continuous_scale="RdYlGn",
                range_color=[-0.3, 0.3],
                title="Score Drift per Test",
                height=380,
            )
            fig2.add_hline(y=0,    line_dash="solid", line_color="gray")
            fig2.add_hline(y=-0.05, line_dash="dash", line_color="orange",
                           annotation_text="Warn threshold")
            fig2.add_hline(y=-0.15, line_dash="dash", line_color="red",
                           annotation_text="Fail threshold")
            st.plotly_chart(fig2, width="stretch")

        # Regressions
        if "status" in df_regression.columns:
            regressions = df_regression[
                df_regression["status"] == "REGRESSION"
            ]
            if not regressions.empty:
                st.subheader("🔴 Regressions Detected")
                show_cols = [c for c in [
                    "test_id", "name", "severity",
                    "score_drift", "reason"
                ] if c in regressions.columns]
                st.dataframe(regressions[show_cols], width="stretch")
            else:
                st.success("✅ No regressions detected")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Performance
# ══════════════════════════════════════════════════════════════════════════════

with tabs[5]:
    if df_perf_raw is None:
        st.info("No performance results yet. Run: `python3 engine/performance_tester.py`")
    else:
        st.subheader("Performance & Load Test Results")

        # Latency comparison
        if "latency" in df_perf_raw:
            lat = df_perf_raw["latency"]
            complexities = list(lat.keys())
            means   = [lat[c]["mean_ms"]   for c in complexities]
            p95s    = [lat[c]["p95_ms"]    for c in complexities]
            medians = [lat[c]["median_ms"] for c in complexities]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Mean",   x=complexities, y=means,   marker_color="#4C9BE8"))
            fig.add_trace(go.Bar(name="Median", x=complexities, y=medians, marker_color="#2ecc71"))
            fig.add_trace(go.Bar(name="P95",    x=complexities, y=p95s,    marker_color="#e74c3c"))
            fig.update_layout(
                barmode="group",
                title="Latency by Prompt Complexity",
                yaxis=dict(title="Latency (ms)"),
                height=380,
            )
            st.plotly_chart(fig, width="stretch")

        # Token analysis
        if "token_analysis" in df_perf_raw:
            df_tok = pd.DataFrame(df_perf_raw["token_analysis"])
            fig2   = px.bar(
                df_tok, x="type",
                y=["input_tokens", "output_tokens"],
                title="Token Usage by Prompt Type",
                barmode="stack",
                height=350,
            )
            st.plotly_chart(fig2, width="stretch")

        # Cost projection
        if "cost_projection" in df_perf_raw:
            proj   = df_perf_raw["cost_projection"]["projections"]
            df_proj = pd.DataFrame(proj)
            fig3   = px.line(
                df_proj, x="calls", y="est_cost_usd",
                title="Projected Cost vs Call Volume",
                markers=True,
                height=350,
                log_x=True,
            )
            fig3.update_layout(
                xaxis=dict(title="Number of Calls (log scale)"),
                yaxis=dict(title="Estimated Cost (USD)"),
            )
            st.plotly_chart(fig3, width="stretch")

        # Throughput + concurrency
        if "throughput" in df_perf_raw and "concurrency" in df_perf_raw:
            t = df_perf_raw["throughput"]
            c = df_perf_raw["concurrency"]
            col1, col2 = st.columns(2)
            col1.metric("Sequential Throughput", f"{t['calls_per_min']} calls/min")
            col2.metric("Concurrent Throughput", f"{c['throughput_cpm']} calls/min")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — Trends
# ══════════════════════════════════════════════════════════════════════════════

with tabs[6]:
    st.subheader("Quality Trends Over Time")

    dfs_to_plot = {}
    if df_functional  is not None: dfs_to_plot["Functional"]  = df_functional
    if df_adversarial is not None: dfs_to_plot["Adversarial"] = df_adversarial

    if not dfs_to_plot:
        st.info("Run multiple test suites to see trends over time.")
    else:
        for name, df in dfs_to_plot.items():
            if "timestamp" not in df.columns:
                continue
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            daily = df.groupby(df["timestamp"].dt.date)["passed"].mean() * 100
            if daily.empty:
                continue
            fig = px.line(
                x=daily.index, y=daily.values,
                title=f"{name} Pass Rate Over Time",
                markers=True,
                height=300,
            )
            fig.update_layout(
                yaxis=dict(title="Pass Rate %", range=[0, 100]),
                xaxis=dict(title="Date"),
            )
            fig.add_hline(y=90, line_dash="dash",
                          line_color="green", annotation_text="Target 90%")
            st.plotly_chart(fig, width="stretch")

    # Cost trends
    all_files = sorted(glob.glob(f"{RESULTS_DIR}/*.csv"))
    if all_files:
        st.subheader("Cumulative API Cost")
        costs = []
        for f in all_files:
            try:
                df_f = pd.read_csv(f)
                if "cost_usd" in df_f.columns:
                    costs.append({
                        "file":     os.path.basename(f),
                        "total_cost": df_f["cost_usd"].sum(),
                    })
            except Exception:
                continue

        if costs:
            df_costs = pd.DataFrame(costs)
            df_costs["cumulative"] = df_costs["total_cost"].cumsum()
            fig = px.line(
                df_costs, x="file", y="cumulative",
                title="Cumulative API Cost Across All Test Runs",
                markers=True,
                height=300,
            )
            st.plotly_chart(fig, width="stretch")
