"""The run summary of the report, plus the run's progress and calls ledger."""

import statistics
from collections import defaultdict
from typing import Any

from dashboard.api.errors import NotFoundError
from multirag_eval import prices
from multirag_eval.evaluation.report import ARM_ORDER, Reference, summarise_run
from multirag_eval.store import Store

_PHASE_ORDER = ("preparation", "query", "cache_rewarm")
_CORPUS = "corpus"


def build_run_summary(store: Store, run_id: str, reference: Reference) -> dict[str, Any]:
    """Give `report.summarise_run` plus what the dashboard shows beside it.

    Args:
        store: The benchmark database.
        run_id: The run.
        reference: Manifest, chunks and questions.

    Returns:
        Every figure of the report, then `filings` (the run's scope), `progress` (answers stored and
        failed per arm) and `price_table_date`.

    Raises:
        NotFoundError: If the run does not exist.
    """
    scope = store.read_run(run_id)
    if scope is None:
        raise NotFoundError(f"run {run_id}")
    summary = summarise_run(store, run_id, reference)
    return summary | {
        "filings": scope.filings,
        "progress": _progress(store, run_id, [row["arm"] for row in summary["quality"]["arms"]]),
        "price_table_date": prices.PRICE_TABLE_DATE,
    }


def build_calls_ledger(store: Store, run_id: str) -> list[dict[str, Any]]:
    """Group the `calls` table by scope, phase, arm and stage, local stages included.

    Args:
        store: The benchmark database.
        run_id: The run; corpus-level rows (`run_id` NULL) are always included.

    Returns:
        One row per group with call counts per status, items, tokens, cost and durations.
    """
    rows = store.read("SELECT * FROM calls WHERE run_id IS NULL OR run_id = ?", (run_id,))
    groups: dict[tuple, list] = defaultdict(list)
    for row in rows:
        scope = _CORPUS if row["run_id"] is None else row["run_id"]
        key = (scope, row["phase"], row["arm"], row["stage"], row["provider"], row["model"])
        groups[key].append(row)
    return [_ledger_row(key, group) for key, group in sorted(groups.items(), key=_ledger_order)]


def _progress(store: Store, run_id: str, arms: list[str]) -> list[dict[str, Any]]:
    """Count the stored answers and the failed ones per answering arm of the report."""
    rows = store.read(
        "SELECT arm, COUNT(*) AS stored, COUNT(error) AS failed FROM answers WHERE run_id = ?"
        " GROUP BY arm",
        (run_id,),
    )
    by_arm = {row["arm"]: row for row in rows}
    return [
        {
            "arm": arm,
            "stored": by_arm[arm]["stored"] if arm in by_arm else 0,
            "failed": by_arm[arm]["failed"] if arm in by_arm else 0,
        }
        for arm in arms
    ]


def _ledger_order(item: tuple) -> tuple:
    """Sort the corpus scope first, then phases in pipeline order, arms in canonical order."""
    scope, phase, arm, stage, _, _ = item[0]
    arm_rank = ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)
    return (scope != _CORPUS, scope, _PHASE_ORDER.index(phase), arm_rank, stage)


def _ledger_row(key: tuple, group: list) -> dict[str, Any]:
    """Aggregate one group of calls."""
    scope, phase, arm, stage, provider, model = key
    durations = [call["duration_ms"] for call in group]
    statuses = [call["status"] for call in group]
    return {
        "scope": scope,
        "phase": phase,
        "arm": arm,
        "stage": stage,
        "provider": provider,
        "model": model,
        "calls": len(group),
        "ok": statuses.count("ok"),
        "blocked": statuses.count("blocked"),
        "errors": statuses.count("error"),
        "items": sum(call["items"] for call in group),
        "tokens_in": sum(call["tokens_in"] or 0 for call in group),
        "tokens_cached": sum(call["tokens_cached"] or 0 for call in group),
        "tokens_out": sum(call["tokens_out"] or 0 for call in group),
        "o200k_tokens": sum(call["o200k_tokens"] or 0 for call in group),
        "cost_usd": sum(call["cost_usd"] for call in group),
        "median_ms": statistics.median(durations),
        "total_ms": sum(durations),
    }
