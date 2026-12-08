"""Tests for the headline view: each arm's figures come from its headline run."""

from typing import Any

from dashboard.api.headline import (
    HEADLINE_BASE_RUN,
    HEADLINE_RUN,
    HEADLINE_RUNS,
    compose_corrected_key,
    compose_questions,
    compose_summary,
    has_headline_runs,
)
from multirag_eval import schemas
from multirag_eval.evaluation.corrections import pair_differences

QUESTIONS = ["q1", "q2", "q3", "q4"]
RUNS = list(dict.fromkeys(HEADLINE_RUNS.values()))
COST_TABLES = ("preparation", "per_query", "latency", "stage_latency", "year_mismatch")
JUDGING = {"judges_agree_share": 0.9, "tiebreak_verdicts": 2, "disputed": 0}


def _arm_rows(run: str, **values: Any) -> list[dict[str, Any]]:
    """Give one row per arm, each tagged with the run it came from."""
    return [{"arm": arm, "run": run, **values} for arm in schemas.ARMS]


def _summary(run: str) -> dict[str, Any]:
    """Give a run summary whose every per-arm row names its run."""
    cost = {table: _arm_rows(run) for table in COST_TABLES}
    cost["preparation"] = _arm_rows(run, preparation_usd=1.0)
    cost["per_query"] = _arm_rows(run, per_query_usd=0.01)
    return {
        "run_id": run,
        "question_count": len(QUESTIONS),
        "quality": {"note": "noise", "arms": _arm_rows(run), "pairs": []} | JUDGING,
        "retrieval": _arm_rows(run),
        "cost_latency": cost | {"full_context": {"run": run}},
        "progress": _arm_rows(run),
        "spend": {"run": run},
    }


def _labels(*correct: str) -> dict[str, dict[str, str | None]]:
    """Give the full-context arm every question right and the other arms only the listed ones."""
    return {
        arm: {q: _label(q in correct or arm == schemas.FULL_CONTEXT) for q in QUESTIONS}
        for arm in schemas.ARMS
    }


def _label(is_correct: bool) -> str:
    """Name a strict label."""
    return "correct" if is_correct else "incorrect"


def _source_runs(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Map each arm of the rows to the run it came from."""
    return {row["arm"]: row["run"] for row in rows}


def test_every_per_arm_table_takes_each_arm_from_its_headline_run() -> None:
    """Accuracy, retrieval, cost, latency and progress rows all come from the mapped runs."""
    headline = compose_summary({run: _summary(run) for run in RUNS}, _labels("q1"), JUDGING)

    assert headline["run_id"] == HEADLINE_RUN
    assert _source_runs(headline["quality"]["arms"]) == HEADLINE_RUNS
    assert _source_runs(headline["retrieval"]) == HEADLINE_RUNS
    assert _source_runs(headline["progress"]) == HEADLINE_RUNS
    for table in COST_TABLES:
        assert _source_runs(headline["cost_latency"][table]) == HEADLINE_RUNS


def test_run_wide_figures_come_from_the_base_run() -> None:
    """Spend and the full-context warm-up are the base run's."""
    headline = compose_summary({run: _summary(run) for run in RUNS}, _labels("q1"), JUDGING)

    assert headline["spend"] == {"run": HEADLINE_BASE_RUN}
    assert headline["cost_latency"]["full_context"] == {"run": HEADLINE_BASE_RUN}


def test_pairs_and_break_even_are_taken_across_the_headline_arms() -> None:
    """Paired differences use the mapped labels; break-even covers every pair of arms."""
    labels = _labels("q1", "q2")
    headline = compose_summary({run: _summary(run) for run in RUNS}, labels, JUDGING)

    assert headline["quality"]["pairs"] == pair_differences(labels)
    assert [(row["a"], row["b"]) for row in headline["cost_latency"]["break_even"]] == [
        (schemas.HYBRID_VERTEX, schemas.FULL_CONTEXT),
        (schemas.HYBRID_VERTEX, schemas.HYBRID_DECISIONS),
        (schemas.FULL_CONTEXT, schemas.HYBRID_DECISIONS),
    ]


def test_corrected_key_takes_each_arm_from_its_headline_run() -> None:
    """Accuracy rows and adjudication labels come from the mapped runs' corrected keys."""
    keys = {
        run: {
            "run_id": run,
            "caveat": "caveat",
            "accuracy": _arm_rows(run),
            "adjudication": [
                {"question_id": "q1"}
                | {f"{arm}_{key}": run for arm in schemas.ARMS for key in ("original", "corrected")}
            ],
        }
        for run in RUNS
    }
    original, corrected = _labels("q1"), _labels("q1", "q2")
    headline = compose_corrected_key(keys, original, corrected)

    assert headline["run_id"] == HEADLINE_RUN
    assert _source_runs(headline["accuracy"]) == HEADLINE_RUNS
    adjudicated = headline["adjudication"][0]
    for arm, run in HEADLINE_RUNS.items():
        assert adjudicated[f"{arm}_original"] == adjudicated[f"{arm}_corrected"] == run
    assert headline["pairs_corrected_key"] == pair_differences(corrected)


def test_question_labels_come_from_each_arms_headline_run() -> None:
    """Each question keeps the base run's order and text, with every arm's label from its run."""
    lists = {
        run: [
            {"question_id": q, "question": f"{q}?", "labels": dict.fromkeys(schemas.ARMS, run)}
            for q in QUESTIONS
        ]
        for run in RUNS
    }
    rows = compose_questions(lists)

    assert [row["question_id"] for row in rows] == QUESTIONS
    assert all(row["labels"] == HEADLINE_RUNS for row in rows)


def test_the_headline_needs_every_mapped_run() -> None:
    """Without one of its runs, such as on a fresh pilot database, there is no headline view."""
    assert has_headline_runs([*RUNS, "pilot"])
    assert not has_headline_runs(["pilot", HEADLINE_BASE_RUN])
