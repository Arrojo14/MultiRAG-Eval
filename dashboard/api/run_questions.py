"""Question list and per-question detail of a run."""

from typing import Any

from dashboard.api.errors import NotFoundError
from multirag_eval.arms import CANDIDATES, CONTEXT
from multirag_eval.evaluation.report import ARM_ORDER, INHERITED, Reference
from multirag_eval.store import Store

_ANSWERS = "SELECT arm, question_id FROM answers WHERE run_id = ?"
_ANSWERS_OF = "SELECT * FROM answers WHERE run_id = ? AND question_id = ?"


def list_questions(store: Store, run_id: str, reference: Reference) -> list[dict[str, Any]]:
    """List the run's questions with each answering arm's final label.

    Args:
        store: The benchmark database.
        run_id: The run.
        reference: Manifest, chunks and questions.

    Returns:
        One row per question in run order; a label is None until the answer is resolved.

    Raises:
        NotFoundError: If the run does not exist.
    """
    scope = _read_scope(store, run_id)
    final = _read_final_verdicts(store, run_id)
    stored = {(r["arm"], r["question_id"]) for r in store.read(_ANSWERS, (run_id,))}
    return [
        {
            "question_id": question_id,
            "company": reference.questions[question_id].company,
            "question": reference.questions[question_id].question,
            "labels": {
                arm: final.get((arm, question_id), {}).get("label")
                for arm in ARM_ORDER
                if (arm, question_id) in stored
            },
        }
        for question_id in scope
    ]


def question_detail(
    store: Store, run_id: str, question_id: str, reference: Reference
) -> dict[str, Any]:
    """Gather one question's answers, verdicts, retrievals and calls for every arm.

    Args:
        store: The benchmark database.
        run_id: The run.
        question_id: The question.
        reference: Manifest, chunks and questions.

    Returns:
        The question, its golden answer, its gold pages and one block per arm that has an answer
        or a retrieval, `jev_bm25` included.

    Raises:
        NotFoundError: If the run does not exist or does not hold the question.
    """
    if question_id not in _read_scope(store, run_id):
        raise NotFoundError(f"question {question_id} in run {run_id}")
    question = reference.questions[question_id]
    final = _read_final_verdicts(store, run_id)
    calls = store.read(
        "SELECT * FROM calls WHERE run_id = ? AND question_id = ? ORDER BY call_id",
        (run_id, question_id),
    )
    answers = {r["arm"]: r for r in store.read(_ANSWERS_OF, (run_id, question_id))}
    verdicts = store.read(
        "SELECT arm, judge, round, label, reason FROM verdicts"
        " WHERE run_id = ? AND question_id = ? ORDER BY round, judge",
        (run_id, question_id),
    )
    retrievals = _read_retrievals(store, run_id, question_id, reference)
    arms = {}
    for arm in ARM_ORDER:
        if arm not in answers and arm not in retrievals:
            continue
        own, inherited = _split_calls(arm, calls)
        answer = answers.get(arm)
        arms[arm] = {
            "answer_text": answer["answer_text"] if answer else None,
            "finish_reason": answer["finish_reason"] if answer else None,
            "error": answer["error"] if answer else None,
            "cache_state": answer["cache_state"] if answer else None,
            "final_label": final.get((arm, question_id), {}).get("label"),
            "method": final.get((arm, question_id), {}).get("method"),
            "verdicts": [dict(v) for v in verdicts if v["arm"] == arm],
            "retrievals": retrievals.get(arm, {CANDIDATES: [], CONTEXT: []}),
            "calls": [dict(c) | {"inherited": False} for c in own]
            + [dict(c) | {"inherited": True} for c in inherited],
            "e2e_ms": _end_to_end(answer, inherited),
            "cost_usd": sum(c["cost_usd"] for c in [*own, *inherited]),
        }
    return {
        "question": question.question,
        "golden_answer": question.golden_answer,
        "gold_pages": question.gold_pages,
        "arms": arms,
    }


def _read_scope(store: Store, run_id: str) -> list[str]:
    """Return the run's question ids, or raise when the run does not exist."""
    scope = store.read_run(run_id)
    if scope is None:
        raise NotFoundError(f"run {run_id}")
    return scope.question_ids


def _read_final_verdicts(store: Store, run_id: str) -> dict[tuple[str, str], dict[str, str]]:
    """Read the final label and its method per `(arm, question_id)`."""
    rows = store.read("SELECT * FROM final_verdicts WHERE run_id = ?", (run_id,))
    return {
        (r["arm"], r["question_id"]): {"label": r["label"], "method": r["method"]} for r in rows
    }


def _read_retrievals(
    store: Store, run_id: str, question_id: str, reference: Reference
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Read the `candidates` and `context` rows per arm, with their chunk text."""
    rows = store.read(
        "SELECT * FROM retrievals WHERE run_id = ? AND question_id = ? ORDER BY stage, rank",
        (run_id, question_id),
    )
    found: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        chunk = reference.chunks[row["chunk_id"]]
        stages = found.setdefault(row["arm"], {CANDIDATES: [], CONTEXT: []})
        stages[row["stage"]].append(
            {
                "rank": row["rank"],
                "chunk_id": chunk.chunk_id,
                "doc_name": chunk.doc_name,
                "pages": [chunk.page_start, chunk.page_end],
                "score": row["score"],
                "gold_hit": bool(row["gold_hit"]),
                "header": chunk.header,
                "body": chunk.body,
            }
        )
    return found


def _split_calls(arm: str, calls: list) -> tuple[list, list]:
    """Split a question's calls into the arm's own and the stages it inherits."""
    own = [c for c in calls if c["arm"] == arm]
    if arm not in INHERITED:
        return own, []
    source, stages = INHERITED[arm]
    done = {c["stage"] for c in own}
    return own, [c for c in calls if c["arm"] == source and c["stage"] in set(stages) - done]


def _end_to_end(answer: Any, inherited: list) -> float | None:
    """Add the inherited stages' durations to the stored end-to-end time."""
    if answer is None or answer["e2e_ms"] is None:
        return None
    return answer["e2e_ms"] + sum(c["duration_ms"] for c in inherited)
