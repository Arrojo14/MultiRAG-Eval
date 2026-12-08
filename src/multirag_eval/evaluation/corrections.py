"""Corrected answer key (R22): rescore a run's stored answers against corrected golden answers.

`create_corrected_run` copies a run's answers to a new run, with no model call, and keeps the
corrections file beside that run's judging files, where `judge export` picks it up for both
rounds and the corrected-key report reads it back.
"""

import itertools
import shutil
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, TypeAdapter

from multirag_eval import schemas
from multirag_eval.evaluation import metrics, report
from multirag_eval.schemas import Question
from multirag_eval.store import RunScope, Store

CORRECTIONS_FILE = "corrections.json"
CORRECTED = "corrected"
CAVEAT = (
    "The questions below were adjudicated because every arm missed them under the original"
    " FinanceBench answer key, so correcting the key can only raise scores. Under the corrected"
    " key, only the questions whose answer was corrected were judged again (blind, as before);"
    " every other question keeps its original-key label."
)
HEADLINE_CAVEAT = (
    "The corrected questions were chosen because every arm missed them, so the correction can"
    " only raise scores."
)

Labels = dict[str, str | None]


class Evidence(BaseModel, frozen=True):
    """Where the filing states the answer.

    Args:
        doc_name: FinanceBench document name.
        pdf_page: The PDF page, as the adjudicator wrote it.
        quote: The supporting text.
    """

    doc_name: str
    pdf_page: int | str
    quote: str


class Correction(BaseModel, frozen=True):
    """One adjudicated golden answer of `benchmark/gold_corrections.json`.

    Args:
        question_id: FinanceBench id.
        decision: `keep_original` or `corrected`.
        original_answer: FinanceBench's golden answer.
        corrected_answer: The answer that replaces it; None when kept.
        evidence: Where the filing states the answer.
        reason: Why the answer was kept or corrected.
    """

    question_id: str
    decision: Literal["keep_original", "corrected"]
    original_answer: str
    corrected_answer: str | None
    evidence: Evidence
    reason: str

    @property
    def is_corrected(self) -> bool:
        """Tell whether the golden answer was replaced."""
        return self.decision == CORRECTED


_CORRECTIONS = TypeAdapter(list[Correction])


def load_corrections(path: Path) -> list[Correction]:
    """Read a corrections file.

    Args:
        path: A JSON list of corrections.

    Returns:
        The corrections in file order.

    Raises:
        FileNotFoundError: If the file is missing.
        pydantic.ValidationError: If an entry does not have the expected shape.
    """
    return _CORRECTIONS.validate_json(path.read_bytes())


def apply_corrections(
    questions: Mapping[str, Question], corrections: Sequence[Correction]
) -> dict[str, Question]:
    """Replace the golden answer of every corrected question.

    Args:
        questions: The golden questions by id.
        corrections: The adjudicated answers; kept ones change nothing.

    Returns:
        The questions by id, with the corrected answers as golden answers.
    """
    replaced = {
        c.question_id: questions[c.question_id].model_copy(
            update={"golden_answer": c.corrected_answer}
        )
        for c in corrections
        if c.is_corrected
    }
    return {**questions, **replaced}


def merge_labels(original: Labels, corrected: Labels, corrected_ids: Collection[str]) -> Labels:
    """Combine one arm's final labels under the corrected key.

    Args:
        original: The final label per question under the original key.
        corrected: The final label per question of the corrected-key run.
        corrected_ids: The questions whose answer was corrected.

    Returns:
        The original labels, with the corrected-key label for each corrected question; None
        (not correct) when the corrected-key run has no label for it.
    """
    return {q: corrected.get(q) if q in corrected_ids else label for q, label in original.items()}


def read_run_corrections(judging_dir: Path, run_id: str) -> list[Correction]:
    """Read the corrections a corrected-key run was created with.

    Args:
        judging_dir: Root of the judging files (`data/judging`).
        run_id: Any run.

    Returns:
        The run's corrections; empty for a run not made by `create_corrected_run`.
    """
    path = judging_dir / run_id / CORRECTIONS_FILE
    return load_corrections(path) if path.is_file() else []


def create_corrected_run(
    store: Store, judging_dir: Path, source_run: str, corrections_path: Path, target_run: str
) -> int:
    """Create a run of the corrected questions holding copies of the source run's answers.

    The new run has the source run's filings and the corrected questions in run order. Only
    the answers of the runnable arms (`schemas.ARMS`) are copied; no call or retrieval is, and
    the source run's rows are only read. The corrections file is copied beside the new run's
    judging files.

    Args:
        store: The benchmark database.
        judging_dir: Root of the judging files (`data/judging`).
        source_run: The run whose answers are rescored, such as `full`.
        corrections_path: The corrections file.
        target_run: The new run, such as `full_corrected`.

    Returns:
        The number of answers copied.

    Raises:
        ValueError: If the source run does not exist or does not hold a corrected question.
        sqlite3.IntegrityError: If the target run already exists.
    """
    scope = store.read_run(source_run)
    if scope is None:
        raise ValueError(f"run {source_run} does not exist")
    ids = {c.question_id for c in load_corrections(corrections_path) if c.is_corrected}
    if unknown := ids - set(scope.question_ids):
        raise ValueError(f"questions not in run {source_run}: {sorted(unknown)}")
    question_ids = [q for q in scope.question_ids if q in ids]
    store.create_run(target_run, RunScope(scope.filings, question_ids, scope.semantic_weight))
    answers = store.read("SELECT * FROM answers WHERE run_id = ?", (source_run,))
    rows = [
        (target_run, *tuple(row)[1:])
        for row in answers
        if row["arm"] in schemas.ARMS and row["question_id"] in ids
    ]
    store.insert_rows("answers", rows)
    (judging_dir / target_run).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(corrections_path, judging_dir / target_run / CORRECTIONS_FILE)
    return len(rows)


def summarise_corrections(
    store: Store, judging_dir: Path, run_id: str, corrected_run: str
) -> dict[str, list[dict[str, Any]]]:
    """Score a run's runnable arms under the original and the corrected key.

    Args:
        store: The benchmark database.
        judging_dir: Root of the judging files (`data/judging`).
        run_id: The run scored under the original key, such as `full`.
        corrected_run: Its corrected-key run, created, judged and resolved.

    Returns:
        `accuracy` per arm and key with Wilson intervals, `pairs_original_key` and
        `pairs_corrected_key` paired bootstraps, and the `adjudication` table.

    Raises:
        ValueError: If the run does not exist or the corrected-key run is not resolved.
        FileNotFoundError: If the corrected-key run has no corrections file.
    """
    scope = store.read_run(run_id)
    if scope is None:
        raise ValueError(f"run {run_id} does not exist")
    corrections = load_corrections(judging_dir / corrected_run / CORRECTIONS_FILE)
    corrected_ids = {c.question_id for c in corrections if c.is_corrected}
    original = read_final_labels(store, run_id, scope.question_ids)
    rescored = read_final_labels(store, corrected_run, sorted(corrected_ids))
    if not any(label for labels in rescored.values() for label in labels.values()):
        raise ValueError(f"run {corrected_run} has no final verdicts: judge and resolve it")
    merged = {arm: merge_labels(original[arm], rescored[arm], corrected_ids) for arm in original}
    accuracy = [
        {"arm": arm, "n": len(scope.question_ids)}
        | _accuracy("original", original[arm])
        | _accuracy(CORRECTED, merged[arm])
        for arm in schemas.ARMS
    ]
    return {
        "accuracy": accuracy,
        "pairs_original_key": pair_differences(original),
        "pairs_corrected_key": pair_differences(merged),
        "adjudication": [_adjudication(c, original, rescored) for c in corrections],
    }


def write_corrected_report(
    run_id: str, summary: Mapping[str, list[dict[str, Any]]], output_path: Path
) -> None:
    """Write the corrected-key report: title, caveat, then one table per summary entry.

    Args:
        run_id: The run scored under the original key.
        summary: The result of `summarise_corrections`.
        output_path: The file to write, such as `data/reports/results_{corrected_run}.md`.
    """
    lines = [f"# Results for run `{run_id}` under a corrected answer key", "", CAVEAT]
    for name, table in summary.items():
        lines += report.render_section(name.replace("_", " ").capitalize(), table, 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_final_labels(store: Store, run_id: str, ids: Sequence[str]) -> dict[str, Labels]:
    """Read the final label per runnable arm and question.

    Args:
        store: The benchmark database.
        run_id: The run.
        ids: The questions to read, in the order the labels keep.

    Returns:
        Per runnable arm, the label per question; None for a missing one.
    """
    rows = store.read(
        "SELECT arm, question_id, label FROM final_verdicts WHERE run_id = ?", (run_id,)
    )
    final = {(arm, question_id): label for arm, question_id, label in rows}
    return {arm: {q: final.get((arm, q)) for q in ids} for arm in schemas.ARMS}


def pair_differences(labels: Mapping[str, Labels]) -> list[dict[str, Any]]:
    """Bootstrap the accuracy difference of every pair of runnable arms.

    Args:
        labels: Per runnable arm, the label per question, every arm in the same question order.

    Returns:
        One row per pair: `a`, `b`, `diff_share` and its 95% interval.
    """
    rows = []
    for a, b in itertools.combinations(schemas.ARMS, 2):
        result = metrics.paired_bootstrap(
            *[[v == "correct" for v in labels[arm].values()] for arm in (a, b)]
        )
        rows.append(
            {"a": a, "b": b, "diff_share": result.diff}
            | {"ci_low_share": result.ci_low, "ci_high_share": result.ci_high}
        )
    return rows


def _accuracy(key: str, labels: Labels) -> dict[str, float]:
    """Strict accuracy and its Wilson interval, columns prefixed by the key's name."""
    values = list(labels.values())
    low, high = metrics.wilson_interval(values.count("correct"), len(values))
    return {
        f"{key}_accuracy_share": metrics.strict_accuracy(values),
        f"{key}_ci_low_share": low,
        f"{key}_ci_high_share": high,
    }


def _adjudication(
    correction: Correction, original: Mapping[str, Labels], rescored: Mapping[str, Labels]
) -> dict[str, Any]:
    """One adjudication row: the decision, its evidence and each arm's label under both keys."""
    evidence = correction.evidence
    row = {
        "question_id": correction.question_id,
        "decision": correction.decision,
        "original_answer": _cell(correction.original_answer),
        "corrected_answer": _cell(correction.corrected_answer),
        "evidence": f"{evidence.doc_name} p. {evidence.pdf_page}",
        "reason": _cell(correction.reason),
    }
    for arm in schemas.ARMS:
        row[f"{arm}_original"] = original[arm].get(correction.question_id)
        row[f"{arm}_corrected"] = (
            rescored[arm].get(correction.question_id) if correction.is_corrected else None
        )
    return row


def _cell(text: str | None) -> str | None:
    """Fit free text into one markdown table cell."""
    return None if text is None else text.replace("\n", " ").replace("|", "\\|")
