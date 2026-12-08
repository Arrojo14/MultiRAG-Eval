"""The headline view: each answering arm's figures taken from the run the README reports for it."""

import functools
import itertools
import operator
from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from dashboard.api.corrected_key import CORRECTED_RUN_SUFFIX, build_corrected_key
from dashboard.api.run_questions import list_questions, question_detail
from dashboard.api.run_summary import build_calls_ledger, build_run_summary
from multirag_eval import schemas
from multirag_eval.evaluation import metrics
from multirag_eval.evaluation.corrections import (
    CORRECTED,
    merge_labels,
    pair_differences,
    read_final_labels,
    read_run_corrections,
)
from multirag_eval.evaluation.report import Reference, judge_agreement
from multirag_eval.store import Store

HEADLINE_RUN = "headline"
HEADLINE_CAPTION = "Hybrid systems: best of six semantic-weight runs (0.65–0.90)."
# The run each arm's figures come from, in report arm order; the README reports the same runs.
HEADLINE_RUNS = {
    schemas.HYBRID_VERTEX: "full_w65",
    schemas.FULL_CONTEXT: "full",
    schemas.HYBRID_DECISIONS: "full_w80",
}
# Scope, spend, warm-ups and every corpus-level figure come from the full-context arm's run.
HEADLINE_BASE_RUN = HEADLINE_RUNS[schemas.FULL_CONTEXT]

_ARM_COST_TABLES = ("preparation", "per_query", "latency", "stage_latency", "year_mismatch")
_KEYS = ("original", CORRECTED)
_TIEBREAKS = "SELECT COUNT(*) FROM verdicts WHERE run_id = ? AND arm = ? AND round = 'tiebreak'"

Labels = dict[str, dict[str, str | None]]
ByRun = Mapping[str, Mapping[str, Any]]


def has_headline_runs(run_ids: Collection[str]) -> bool:
    """Tell whether every run the headline view draws on exists.

    Args:
        run_ids: The stored runs.

    Returns:
        True when each arm's headline run is among them.
    """
    return set(HEADLINE_RUNS.values()) <= set(run_ids)


def count_headline_answers(store: Store) -> int:
    """Count the answers the headline view shows, each arm's from its run.

    Args:
        store: The benchmark database.

    Returns:
        The stored answers of every arm in its headline run.
    """
    query = "SELECT COUNT(*) FROM answers WHERE run_id = ? AND arm = ?"
    return sum(store.read(query, (run, arm))[0][0] for arm, run in HEADLINE_RUNS.items())


def build_headline_summary(store: Store, reference: Reference) -> dict[str, Any]:
    """Give the run summary of the headline view.

    Args:
        store: The benchmark database.
        reference: Manifest, chunks and questions.

    Returns:
        The `build_run_summary` fields, each arm's rows from its headline run.

    Raises:
        NotFoundError: If a headline run does not exist.
    """
    summaries = {run: build_run_summary(store, run, reference) for run in _headline_runs()}
    labels = _read_labels(store, _question_ids(store))
    return compose_summary(summaries, labels, _read_judging(store))


def build_headline_corrected_key(store: Store, judging_dir: Path) -> dict[str, Any] | None:
    """Give the original-key against corrected-key results of the headline view.

    Args:
        store: The benchmark database.
        judging_dir: Root of the judging files (`data/judging`).

    Returns:
        The `build_corrected_key` fields, each arm's from its headline run; None when a headline
        run has no corrected-key run.

    Raises:
        NotFoundError: If a corrected-key run is not resolved, or a headline run does not exist.
    """
    keys = {run: build_corrected_key(store, judging_dir, run) for run in _headline_runs()}
    if any(key is None for key in keys.values()):
        return None
    original, corrected = _read_key_labels(store, judging_dir, _question_ids(store))
    return compose_corrected_key(keys, original, corrected)


def build_headline_calls(store: Store) -> list[dict[str, Any]]:
    """Group the corpus-level calls and each arm's calls in its headline run.

    Args:
        store: The benchmark database.

    Returns:
        The `build_calls_ledger` rows: the corpus scope, then each arm's own groups.
    """
    ledgers = {run: build_calls_ledger(store, run) for run in _headline_runs()}
    corpus = [row for row in ledgers[HEADLINE_BASE_RUN] if row["scope"] != HEADLINE_BASE_RUN]
    return corpus + [
        row
        for arm, run in HEADLINE_RUNS.items()
        for row in ledgers[run]
        if row["scope"] == run and row["arm"] == arm
    ]


def list_headline_questions(store: Store, reference: Reference) -> list[dict[str, Any]]:
    """List the headline questions with each arm's final label from its headline run.

    Args:
        store: The benchmark database.
        reference: Manifest, chunks and questions.

    Returns:
        The `list_questions` rows of the base run, labels taken per arm.

    Raises:
        NotFoundError: If a headline run does not exist.
    """
    lists = {run: list_questions(store, run, reference) for run in _headline_runs()}
    return compose_questions(lists)


def headline_question_detail(
    store: Store, question_id: str, reference: Reference
) -> dict[str, Any]:
    """Gather one question's answer, verdicts, retrievals and calls per arm from its headline run.

    Args:
        store: The benchmark database.
        question_id: The question.
        reference: Manifest, chunks and questions.

    Returns:
        The `question_detail` of the base run, each arm's block from its headline run.

    Raises:
        NotFoundError: If a headline run does not exist or does not hold the question.
    """
    details = {run: question_detail(store, run, question_id, reference) for run in _headline_runs()}
    arms = {
        arm: details[run]["arms"][arm]
        for arm, run in HEADLINE_RUNS.items()
        if arm in details[run]["arms"]
    }
    return details[HEADLINE_BASE_RUN] | {"arms": arms}


def compose_summary(summaries: ByRun, labels: Labels, judging: dict[str, Any]) -> dict[str, Any]:
    """Assemble the headline summary from the headline runs' summaries.

    Args:
        summaries: `build_run_summary` of every headline run, by run.
        labels: Each arm's final label per question, from its headline run.
        judging: The headline arms' `judges_agree_share`, `tiebreak_verdicts` and `disputed`.

    Returns:
        The base run's summary with every per-arm table, the pairs and the break-even taken
        across the headline runs.
    """
    base = summaries[HEADLINE_BASE_RUN]
    cost = base["cost_latency"] | {
        table: _pick_arm_rows(summaries, "cost_latency", table) for table in _ARM_COST_TABLES
    }
    cost["break_even"] = _break_even(cost["preparation"], cost["per_query"])
    quality = (
        base["quality"]
        | judging
        | {
            "arms": _pick_arm_rows(summaries, "quality", "arms"),
            "pairs": pair_differences(labels),
        }
    )
    return base | {
        "run_id": HEADLINE_RUN,
        "quality": quality,
        "retrieval": _pick_arm_rows(summaries, "retrieval"),
        "cost_latency": cost,
        "progress": _pick_arm_rows(summaries, "progress"),
    }


def compose_corrected_key(keys: ByRun, original: Labels, corrected: Labels) -> dict[str, Any]:
    """Assemble the headline corrected-key results from the headline runs' results.

    Args:
        keys: `build_corrected_key` of every headline run, by run.
        original: Each arm's original-key label per question, from its headline run.
        corrected: Each arm's corrected-key label per question, from its headline run.

    Returns:
        The base run's results with each arm's accuracy and adjudication labels from its
        headline run, and the pairs taken across the headline runs.
    """
    base = keys[HEADLINE_BASE_RUN]
    return base | {
        "run_id": HEADLINE_RUN,
        "corrected_run": f"{HEADLINE_RUN}{CORRECTED_RUN_SUFFIX}",
        "accuracy": _pick_arm_rows(keys, "accuracy"),
        "pairs_original_key": pair_differences(original),
        "pairs_corrected_key": pair_differences(corrected),
        "adjudication": [_adjudication_row(row, keys) for row in base["adjudication"]],
    }


def compose_questions(lists: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Assemble the headline question list from the headline runs' lists.

    Args:
        lists: `list_questions` of every headline run, by run.

    Returns:
        The base run's rows, each arm's label from its headline run.
    """
    by_id = {run: {row["question_id"]: row for row in rows} for run, rows in lists.items()}
    return [
        row | {"labels": _arm_labels(by_id, row["question_id"])} for row in lists[HEADLINE_BASE_RUN]
    ]


def _headline_runs() -> list[str]:
    """List the headline runs once each."""
    return list(dict.fromkeys(HEADLINE_RUNS.values()))


def _question_ids(store: Store) -> list[str]:
    """Read the base run's questions, which every headline run shares."""
    scope = store.read_run(HEADLINE_BASE_RUN)
    return scope.question_ids if scope else []


def _read_labels(store: Store, ids: list[str]) -> Labels:
    """Read each arm's original-key final labels from its headline run."""
    return {arm: read_final_labels(store, run, ids)[arm] for arm, run in HEADLINE_RUNS.items()}


def _read_key_labels(store: Store, judging_dir: Path, ids: list[str]) -> tuple[Labels, Labels]:
    """Read each arm's labels under the original and the corrected key from its headline run."""
    original = _read_labels(store, ids)
    corrected = {}
    for arm, run in HEADLINE_RUNS.items():
        corrected_run = f"{run}{CORRECTED_RUN_SUFFIX}"
        changes = read_run_corrections(judging_dir, corrected_run)
        changed = {change.question_id for change in changes if change.is_corrected}
        rescored = read_final_labels(store, corrected_run, sorted(changed))[arm]
        corrected[arm] = merge_labels(original[arm], rescored, changed)
    return original, corrected


def _read_judging(store: Store) -> dict[str, Any]:
    """Count the headline arms' agreement, tie-break verdicts and disputed answers."""
    methods: Counter[str] = Counter()
    tiebreaks = 0
    for arm, run in HEADLINE_RUNS.items():
        rows = store.read(
            "SELECT method FROM final_verdicts WHERE run_id = ? AND arm = ?", (run, arm)
        )
        methods.update(row["method"] for row in rows)
        tiebreaks += store.read(_TIEBREAKS, (run, arm))[0][0]
    return {
        "judges_agree_share": judge_agreement(methods),
        "tiebreak_verdicts": tiebreaks,
        "disputed": methods["disputed"],
    }


def _pick_arm_rows(by_run: ByRun, *keys: str) -> list[dict[str, Any]]:
    """Follow the keys into each run's result and keep each arm's rows from its headline run."""
    rows = []
    for arm, run in HEADLINE_RUNS.items():
        table = functools.reduce(operator.getitem, keys, by_run[run])
        rows += [row for row in table if row["arm"] == arm]
    return rows


def _break_even(preparation: list[dict[str, Any]], per_query: list[dict[str, Any]]) -> list:
    """Find where each pair of headline arms' total cost lines cross."""
    prep = {row["arm"]: row["preparation_usd"] for row in preparation}
    perq = {row["arm"]: row["per_query_usd"] for row in per_query}
    return [
        {"a": a, "b": b, "queries": metrics.break_even_queries(prep[a], perq[a], prep[b], perq[b])}
        for a, b in itertools.combinations(HEADLINE_RUNS, 2)
    ]


def _adjudication_row(row: dict[str, Any], keys: ByRun) -> dict[str, Any]:
    """Take each arm's labels of one adjudicated question from its headline run."""
    merged = dict(row)
    for arm, run in HEADLINE_RUNS.items():
        own = next(r for r in keys[run]["adjudication"] if r["question_id"] == row["question_id"])
        merged |= {f"{arm}_{key}": own[f"{arm}_{key}"] for key in _KEYS}
    return merged


def _arm_labels(by_id: Mapping[str, Mapping[str, Any]], question_id: str) -> dict[str, Any]:
    """Take each answered arm's label of one question from its headline run."""
    return {
        arm: by_id[run][question_id]["labels"][arm]
        for arm, run in HEADLINE_RUNS.items()
        if arm in by_id[run][question_id]["labels"]
    }
