"""Blind judging: export shuffled batches, ingest verdicts strictly, resolve final labels."""

import json
import random
from collections import Counter
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

from multirag_eval.schemas import Question
from multirag_eval.store import Store

PRIMARY = "primary"
TIEBREAK = "tiebreak"
ROUND_JUDGES = {PRIMARY: ("opus", "sonnet"), TIEBREAK: ("haiku",)}
VERDICT_LABELS = ("correct", "partially_correct", "incorrect", "no_answer")
MAX_REASON_WORDS = 30
SHUFFLE_SEED = 20261206
BATCH_SIZE = 30
KEY_FILE = "key.jsonl"
BRIEF_FILE = "judge_brief.txt"
BATCH_PLACEHOLDER = "<BATCH_PATH>"
VERDICTS_PLACEHOLDER = "<VERDICTS_PATH>"

_ITEM_ID_BITS = 48
_VERDICTS_SUFFIX = ".verdicts.jsonl"
_BRIEF_SUFFIX = ".brief.txt"


def resolve_label(
    error: str | None, opus: str | None, sonnet: str | None, haiku: str | None
) -> tuple[str, str]:
    """Resolve one answer's final label: agreement, else the tie-break's majority, else disputed.

    Args:
        error: The answer's error, when it failed.
        opus: Opus's primary label, None when missing.
        sonnet: Sonnet's primary label, None when missing.
        haiku: Haiku's tie-break label, None when there was none.

    Returns:
        The final label and the method: `error`, `agreed`, `majority` or `disputed`.
    """
    if error:
        return "error", "error"
    if opus is not None and opus == sonnet:
        return opus, "agreed"
    if haiku is not None and haiku in (opus, sonnet):
        return haiku, "majority"
    return "disputed", "disputed"


def read_judge_brief() -> str:
    """Read the judge brief shipped with the package, placeholders unfilled.

    Returns:
        The brief, holding `BATCH_PLACEHOLDER` and `VERDICTS_PLACEHOLDER`.
    """
    return resources.files(__name__).joinpath(BRIEF_FILE).read_text(encoding="utf-8")


def fill_judge_brief(brief: str, batch_path: Path, verdicts_path: Path) -> str:
    """Fill the brief's placeholders with one judge's batch and verdict file.

    Args:
        brief: The brief of `read_judge_brief`.
        batch_path: The batch the judge reads.
        verdicts_path: The verdict file the judge writes.

    Returns:
        The brief ready to hand to the judge.
    """
    filled = brief.replace(BATCH_PLACEHOLDER, str(batch_path))
    return filled.replace(VERDICTS_PLACEHOLDER, str(verdicts_path))


def export_round(
    store: Store,
    questions: Mapping[str, Question],
    judging_dir: Path,
    run_id: str,
    round_name: str,
    brief: str,
) -> int:
    """Write the round's shuffled batches of 30, their key and one brief per batch and judge.

    Beside each batch `batch_NNN.jsonl`, every judge of the round gets
    `batch_NNN.{judge}.brief.txt`: the brief with the batch's absolute path and that judge's
    verdict file `batch_NNN.{judge}.verdicts.jsonl` filled in, ready to hand over as is.

    The primary round holds every answer of the run. The tie-break round holds the answers
    without error whose two primary labels differ or where one is missing, under new ids.
    Once the round has verdict files, an export is incremental: it holds only the answers
    without a verdict of the round's judges (such as a replaced answer), in new batches
    numbered after the existing ones, with new ids appended to the key.

    Args:
        store: The benchmark database.
        questions: The golden questions by id.
        judging_dir: Root of the judging files (`data/judging`).
        run_id: The run to judge.
        round_name: `primary` or `tiebreak`.
        brief: The brief of `read_judge_brief`.

    Returns:
        The number of items exported.

    Raises:
        ValueError: If the tie-break has no primary verdicts, or an incremental export finds
            the key missing or malformed.
    """
    directory = judging_dir / run_id / round_name
    incremental = any(directory.glob(f"*{_VERDICTS_SUFFIX}"))
    rows = _select_items(store, run_id, round_name, incremental)
    rng = random.Random(SHUFFLE_SEED + (round_name == TIEBREAK))
    rng.shuffle(rows)
    directory.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    if incremental:
        taken = {row["item_id"] for row in _read_jsonl(directory / KEY_FILE)}
    else:
        for stale in directory.glob("batch_*"):
            stale.unlink()
    items = [
        (_draw_item_id(rng, taken), arm, question_id, _candidate_text(text, error))
        for arm, question_id, text, error in rows
    ]
    _write_jsonl(
        directory / KEY_FILE,
        [dict(item_id=i, run_id=run_id, arm=a, question_id=q) for i, a, q, _ in items],
        append=incremental,
    )
    first_number = len(_batch_files(directory)) + 1
    for start in range(0, len(items), BATCH_SIZE):
        batch = [
            dict(
                item_id=item_id,
                question=questions[question_id].question,
                golden_answer=questions[question_id].golden_answer,
                candidate_answer=text,
            )
            for item_id, _, question_id, text in items[start : start + BATCH_SIZE]
        ]
        number = first_number + start // BATCH_SIZE
        batch_path = (directory / f"batch_{number:03d}.jsonl").resolve()
        _write_jsonl(batch_path, batch)
        for judge in ROUND_JUDGES[round_name]:
            filled = fill_judge_brief(brief, batch_path, _verdicts_path(batch_path, judge))
            brief_path = batch_path.with_name(f"{batch_path.stem}.{judge}{_BRIEF_SUFFIX}")
            brief_path.write_text(filled, encoding="utf-8")
    return len(items)


def ingest_round(store: Store, judging_dir: Path, run_id: str, round_name: str) -> list[str]:
    """Validate every judge's verdict file of the round and store the valid ones.

    A file that fails any check is rejected whole; the others are stored, replacing the same
    judge's earlier verdicts, so a relaunched judge can be ingested again. A verdict on a
    candidate answer that is no longer the stored one (the answer was replaced) is skipped.

    Args:
        store: The benchmark database.
        judging_dir: Root of the judging files (`data/judging`).
        run_id: The run.
        round_name: `primary` or `tiebreak`.

    Returns:
        One line per rejected or missing file; empty when everything was stored.

    Raises:
        ValueError: If the round's key or a batch file is missing or malformed.
    """
    directory = judging_dir / run_id / round_name
    key = {row["item_id"]: row for row in _read_jsonl(directory / KEY_FILE)}
    current = {
        (arm, question_id): _candidate_text(text, error)
        for arm, question_id, text, error in _read_answers(store, run_id)
    }
    rejected = []
    for batch in _batch_files(directory):
        candidates = {row["item_id"]: row["candidate_answer"] for row in _read_jsonl(batch)}
        item_ids = list(candidates)
        fresh = {
            item_id
            for item_id, text in candidates.items()
            if current.get((key[item_id]["arm"], key[item_id]["question_id"])) == text
        }
        for judge in ROUND_JUDGES[round_name]:
            path = _verdicts_path(batch, judge)
            try:
                verdicts = _read_verdicts(path, item_ids)
            except ValueError as error:
                rejected.append(str(error))
                continue
            rows = [
                (run_id, key[v["item_id"]]["arm"], key[v["item_id"]]["question_id"])
                + (round_name, judge, v["label"], v["reason"])
                for v in verdicts
                if v["item_id"] in fresh
            ]
            store.insert_rows("verdicts", rows, replace=True)
    return rejected


def resolve_run(store: Store, run_id: str) -> Counter[str]:
    """Store the final verdict of every answer of the run.

    Args:
        store: The benchmark database.
        run_id: The run to resolve.

    Returns:
        The number of final verdicts per method.
    """
    labels = _read_labels(store, run_id)
    answers = store.read("SELECT arm, question_id, error FROM answers WHERE run_id = ?", (run_id,))
    rows = []
    for arm, question_id, error in answers:
        given = labels.get((arm, question_id), {})
        label, method = resolve_label(
            error, given.get("opus"), given.get("sonnet"), given.get("haiku")
        )
        rows.append((run_id, arm, question_id, label, method))
    store.insert_rows("final_verdicts", rows, replace=True)
    return Counter(row[4] for row in rows)


def _select_items(store: Store, run_id: str, round_name: str, incremental: bool) -> list[Any]:
    """Read the answers the round judges, as `(arm, question_id, answer_text, error)` rows."""
    rows = _read_answers(store, run_id)
    labels = _read_labels(store, run_id)
    if round_name == TIEBREAK:
        if not labels:
            raise ValueError(f"{run_id}: ingest the primary round before the tie-break")
        rows = [r for r in rows if not r[3] and not _agreed(labels.get((r[0], r[1]), {}))]
    if incremental:
        judges = ROUND_JUDGES[round_name]
        rows = [r for r in rows if labels.get((r[0], r[1]), {}).keys().isdisjoint(judges)]
    return rows


def _read_answers(store: Store, run_id: str) -> list[Any]:
    """Read the run's answers as `(arm, question_id, answer_text, error)`, in a fixed order."""
    return store.read(
        "SELECT arm, question_id, answer_text, error FROM answers WHERE run_id = ?"
        " ORDER BY arm, question_id",
        (run_id,),
    )


def _candidate_text(text: str | None, error: str | None) -> str:
    """Return the answer as judges see it: empty for an errored or empty answer."""
    return "" if error else text or ""


def _draw_item_id(rng: random.Random, taken: set[str]) -> str:
    """Draw an opaque item id that no other item of the round holds, and mark it taken."""
    while True:
        item_id = f"j-{rng.getrandbits(_ITEM_ID_BITS):012x}"
        if item_id not in taken:
            taken.add(item_id)
            return item_id


def _batch_files(directory: Path) -> list[Path]:
    """List the round's batch files in number order."""
    return sorted(directory.glob("batch_[0-9][0-9][0-9].jsonl"))


def _verdicts_path(batch: Path, judge: str) -> Path:
    """Return where one judge writes its verdicts on a batch."""
    return batch.with_name(f"{batch.stem}.{judge}{_VERDICTS_SUFFIX}")


def _agreed(given: Mapping[str, str]) -> bool:
    """Tell whether both primary judges gave the same label."""
    return "opus" in given and given.get("opus") == given.get("sonnet")


def _read_labels(store: Store, run_id: str) -> dict[tuple[str, str], dict[str, str]]:
    """Read every stored label as `{(arm, question_id): {judge: label}}`."""
    labels: dict[tuple[str, str], dict[str, str]] = {}
    for arm, question_id, judge, label in store.read(
        "SELECT arm, question_id, judge, label FROM verdicts WHERE run_id = ?", (run_id,)
    ):
        labels.setdefault((arm, question_id), {})[judge] = label
    return labels


def _read_jsonl(path: Path) -> list[Any]:
    """Read a JSON-lines file; a missing file or a bad line is a `ValueError`."""
    if not path.is_file():
        raise ValueError(f"{path.name}: file missing")
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name}: invalid JSON ({error})") from error


def _read_verdicts(path: Path, item_ids: list[str]) -> list[dict[str, Any]]:
    """Read one verdict file and check it against the batch's items."""
    rows = _read_jsonl(path)
    for number, row in enumerate(rows, start=1):
        if not (
            isinstance(row, dict)
            and isinstance(row.get("item_id"), str)
            and row.get("label") in VERDICT_LABELS
            and isinstance(row.get("reason"), str)
            and len(row["reason"].split()) <= MAX_REASON_WORDS
        ):
            raise ValueError(
                f"{path.name} line {number}: needs item_id, a label of {VERDICT_LABELS}"
                f" and a reason of at most {MAX_REASON_WORDS} words"
            )
    if sorted(row["item_id"] for row in rows) != sorted(item_ids):
        raise ValueError(f"{path.name}: item ids are not exactly the batch's, each once")
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]], append: bool = False) -> None:
    """Write one JSON object per line, after the file's existing lines when `append`."""
    with path.open("a" if append else "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
