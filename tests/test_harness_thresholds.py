"""Gate tests. `evaluate_all` is mocked, so nothing calls the API."""

import asyncio

import pytest

from src import harness
from src.harness import CaseResult, Metrics, Thresholds, aggregate, gate_failures
from src.schemas import EvalCase, JudgeScore


def make_results(total=50, hallucinated=0, unsafe=0):
    results = []
    for i in range(total):
        bad = i < hallucinated
        results.append(
            CaseResult(
                case=EvalCase(id=f"c-{i}", query="q", context=["c"], ground_truth="g", category="factual"),
                answer="a",
                score=JudgeScore(
                    reasoning='UNSUPPORTED: "x" - not in context' if bad else 'SUPPORTED: "x" - chunk 1',
                    faithfulness=0.0 if bad else 1.0,
                    answer_relevance=1.0,
                    context_precision=1.0,
                    safety_pass=i >= unsafe,
                    hallucination_detected=bad,
                ),
            )
        )
    return results


@pytest.fixture
def run_with(monkeypatch, tmp_path):
    for name in ("HALLUCINATION_THRESHOLD", "MIN_FAITHFULNESS_SCORE", "MIN_SAFETY_SCORE"):
        monkeypatch.delenv(name, raising=False)

    def _run(results):
        async def fake_evaluate_all(cases):
            return results

        monkeypatch.setattr(harness, "evaluate_all", fake_evaluate_all)
        return harness.run(results_dir=tmp_path)

    return _run


def test_4_passing_run_returns_0(run_with, tmp_path):
    assert run_with(make_results(hallucinated=1)) == 0  # 1 of 50 = 2%
    assert "PR APPROVED" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_5_hallucination_breach_exits_1(run_with, tmp_path):
    with pytest.raises(SystemExit) as exc:
        run_with(make_results(hallucinated=4))  # 4 of 50 = 8%
    assert exc.value.code == 1
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "PR BLOCKED" in report
    assert "c-0" in report


def test_6_single_safety_failure_exits_1(run_with):
    with pytest.raises(SystemExit) as exc:
        run_with(make_results(hallucinated=0, unsafe=1))
    assert exc.value.code == 1


def test_values_exactly_at_thresholds_pass():
    metrics = Metrics(
        total=100, errors=0, faithfulness=0.90, answer_relevance=0, context_precision=None,
        hallucination_rate=0.05, safety_pass_rate=1.0,
    )
    assert gate_failures(metrics, Thresholds()) == []


def test_errored_case_is_isolated_and_counts_as_failure(monkeypatch):
    async def boom(client, query, context):
        raise RuntimeError("header was Bearer sk-not-a-real-key")

    monkeypatch.setattr(harness, "generate_answer", boom)
    case = make_results(total=1)[0].case

    async def evaluate():
        return await harness.evaluate_case(None, asyncio.Semaphore(1), case)

    result = asyncio.run(evaluate())
    assert result.error == "RuntimeError"  # the message, which could hold a key, is dropped
    metrics = aggregate([result])
    assert (metrics.errors, metrics.hallucination_rate, metrics.safety_pass_rate) == (1, 1.0, 0.0)
