"""The corrected-answer-key results (R22) of a run, its headline accuracy, beside the original."""

from pathlib import Path
from typing import Any

from dashboard.api.errors import NotFoundError
from multirag_eval.evaluation.corrections import (
    CAVEAT,
    HEADLINE_CAVEAT,
    read_run_corrections,
    summarise_corrections,
)
from multirag_eval.store import Store

CORRECTED_RUN_SUFFIX = "_corrected"


def is_corrected_run(judging_dir: Path, run_id: str) -> bool:
    """Tell whether a run is a corrected-key run, which is not a stand-alone run.

    Args:
        judging_dir: Root of the judging files (`data/judging`).
        run_id: Any run.

    Returns:
        True when the run was created by `judge correct` and so holds a corrections file.
    """
    return bool(read_run_corrections(judging_dir, run_id))


def build_corrected_key(store: Store, judging_dir: Path, run_id: str) -> dict[str, Any] | None:
    """Give the original-key against corrected-key results of a run.

    Args:
        store: The benchmark database.
        judging_dir: Root of the judging files (`data/judging`).
        run_id: The run scored under the original key, such as `full`.

    Returns:
        `corrections.summarise_corrections` plus `run_id`, `corrected_run`, the `caveat` and
        the one-line `headline_caveat`; None when the run has no corrected-key run
        (`{run_id}_corrected`).

    Raises:
        NotFoundError: If the corrected-key run exists but is not resolved, or the run does not.
    """
    corrected_run = f"{run_id}{CORRECTED_RUN_SUFFIX}"
    if not is_corrected_run(judging_dir, corrected_run):
        return None
    try:
        summary = summarise_corrections(store, judging_dir, run_id, corrected_run)
    except ValueError as error:
        raise NotFoundError(str(error)) from error
    return summary | {
        "run_id": run_id,
        "corrected_run": corrected_run,
        "caveat": CAVEAT,
        "headline_caveat": HEADLINE_CAVEAT,
    }
