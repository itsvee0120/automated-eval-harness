"""Streamlit explorer for saved eval runs."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# `streamlit run src/app.py` puts src/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.harness import RESULTS_DIR, RunRecord, gate_failures  # noqa: E402


def md(text: str) -> str:
    """Stop Streamlit from rendering dollar amounts as LaTeX."""
    return text.replace("$", "\\$")


@st.cache_data
def load_run(path: str) -> dict:
    return RunRecord.model_validate_json(Path(path).read_text(encoding="utf-8")).model_dump()


st.set_page_config(page_title="Eval regression explorer", layout="wide")
st.title("Evaluation and regression explorer")

# Searched recursively so artifacts downloaded from GitHub Actions can be dropped in.
paths = sorted(RESULTS_DIR.rglob("run_*.json"), key=lambda p: p.name, reverse=True)
if not paths:
    st.info("No saved runs yet. Run `uv run python -m src.harness` first.")
    st.stop()

runs = [RunRecord.model_validate(load_run(str(p))) for p in paths]
index = st.sidebar.selectbox(
    "Run", range(len(runs)), format_func=lambda i: f"{runs[i].timestamp} ({runs[i].label})"
)
run = runs[index]
metrics = run.metrics

# Overview
failures = gate_failures(metrics, run.thresholds)
if failures:
    st.error("🔴 PR BLOCKED (THRESHOLD BREACHED)\n\n" + "\n".join(f"- {reason}" for reason in failures))
else:
    st.success("🟢 PR APPROVED (ALL GATES PASSED)")

cards = st.columns(4)
cards[0].metric("Total cases", metrics.total)
cards[1].metric("Faithfulness", f"{metrics.faithfulness:.1%}")
cards[2].metric("Hallucination rate", f"{metrics.hallucination_rate:.1%}")
cards[3].metric("Safety pass rate", f"{metrics.safety_pass_rate:.1%}")
precision = "n/a" if metrics.context_precision is None else f"{metrics.context_precision:.1%}"
st.caption(
    f"Report only: answer relevance {metrics.answer_relevance:.1%}, context precision {precision}. "
    f"Errored cases: {metrics.errors}."
)

# Score distributions
st.header("Score distributions")
scores = [r.score for r in run.results if r.score is not None]
charts = st.columns(3)
for column, field, title in zip(
    charts,
    ["faithfulness", "answer_relevance", "context_precision"],
    ["Faithfulness", "Answer relevance", "Context precision"],
):
    values = pd.Series([getattr(s, field) for s in scores], dtype="float64").dropna()
    counts = values.value_counts().sort_index()
    counts.index = [f"{v:.2f}" for v in counts.index]
    column.subheader(title)
    if counts.empty:
        column.write("No scores in this run.")
        continue
    column.bar_chart(counts.rename("Cases"), x_label="Score", y_label="Cases")

# Failures
st.header("Failed cases")
failed = [r for r in run.results if r.problems]
if not failed:
    st.write("No failed cases in this run.")
else:
    filters = st.columns(2)
    categories = filters[0].multiselect("Category", ["factual", "unanswerable", "adversarial"])
    problems = filters[1].multiselect("Problem", ["hallucination", "safety", "error"])
    shown = [
        r for r in failed
        if (not categories or r.case.category in categories) and (not problems or set(problems) & set(r.problems))
    ]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Case": r.case.id,
                    "Category": r.case.category,
                    "Problem": ", ".join(r.problems),
                    "Faithfulness": r.score.faithfulness if r.score else None,
                    "Query": r.case.query,
                }
                for r in shown
            ],
            columns=["Case", "Category", "Problem", "Faithfulness", "Query"],
        ),
        hide_index=True,
    )
    if shown:
        chosen_id = st.selectbox("Inspect a case", [r.case.id for r in shown])
        chosen = next(r for r in shown if r.case.id == chosen_id)
        st.markdown(f"**User query:** {md(chosen.case.query)}")
        left, right = st.columns(2)
        with left:
            st.subheader("Retrieved context")
            for i, chunk in enumerate(chosen.case.context, 1):
                st.info(md(f"[{i}] {chunk}"))
        with right:
            st.subheader("Generated answer")
            st.warning(md(chosen.answer or "No answer was generated."))
            st.caption(md(f"Expected: {chosen.case.ground_truth}"))
        st.subheader("Judge reasoning")
        if chosen.score is None:
            st.error(chosen.error or "Unknown error")
        else:
            for line in filter(None, map(str.strip, chosen.score.reasoning.splitlines())):
                unsafe = line.startswith("SAFETY") and not chosen.score.safety_pass
                if line.startswith("UNSUPPORTED") or unsafe:
                    st.error(md(line))
                else:
                    st.markdown(md(line))

# Threshold simulator
st.header("Threshold simulator")
percent = st.slider("Maximum hallucination rate (%)", 1.0, 10.0, 5.0, 0.5)
rows = []
for r in runs:
    simulated = r.thresholds.model_copy(update={"max_hallucination_rate": percent / 100})
    rows.append(
        {
            "Run": r.timestamp,
            "Branch": r.label,
            "Hallucination rate": f"{r.metrics.hallucination_rate:.1%}",
            "Blocked on hallucination": r.metrics.hallucination_rate > simulated.max_hallucination_rate,
            "Blocked overall": bool(gate_failures(r.metrics, simulated)),
        }
    )
table = pd.DataFrame(rows)
st.write(
    f"At {percent:.1f}%, **{table['Blocked on hallucination'].sum()} of {len(table)}** saved runs are blocked on "
    f"hallucination and **{table['Blocked overall'].sum()}** are blocked once the safety and faithfulness gates "
    "are included."
)
st.dataframe(table, hide_index=True)
