"""Tests for the key masking of stored errors, `has_call` (R18) and the runs migration (R26)."""

import sqlite3
from pathlib import Path

from multirag_eval.schemas import STATUS_ERROR, STATUS_OK
from multirag_eval.store import (
    SCHEMA,
    SECRET_MASK,
    AnswerRecord,
    CallRecord,
    RunScope,
    Store,
    connect,
    mask_secrets,
)

KEY = "sk-live-0123456789"
RUNS_BEFORE_R26 = (
    "CREATE TABLE runs (run_id TEXT PRIMARY KEY, filings_json TEXT NOT NULL,"
    " question_ids_json TEXT NOT NULL, created_at TEXT NOT NULL)"
)


def _store() -> Store:
    """Open an in-memory store that masks `KEY`."""
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(SCHEMA)
    return Store(connection, [KEY])


def _call(status: str, error: str | None = None) -> CallRecord:
    """Build a `warm_cache` call row of run `r`."""
    return CallRecord(
        run_id="r",
        arm="full_context",
        phase="preparation",
        stage="warm_cache",
        question_id=None,
        provider="subq",
        model="m",
        items=1,
        tokens_in=None,
        tokens_cached=None,
        tokens_out=None,
        o200k_tokens=None,
        cost_usd=0.0,
        duration_ms=1.0,
        status=status,
        error=error,
    )


def test_masking_replaces_every_occurrence_of_every_key() -> None:
    """Both keys disappear from a text that quotes them more than once."""
    text = f"401 for {KEY}; retry with {KEY} or other-key"

    masked = mask_secrets(text, [KEY, "other-key"])

    assert masked == f"401 for {SECRET_MASK}; retry with {SECRET_MASK} or {SECRET_MASK}"


def test_masking_ignores_an_empty_secret() -> None:
    """An empty key would otherwise mask between every character."""
    assert mask_secrets("plain text", [""]) == "plain text"


def test_a_failed_call_and_a_failed_answer_are_stored_without_the_key() -> None:
    """The `error` columns of `calls` and `answers` never hold a configured key."""
    store = _store()
    error = f"AuthenticationError: bad key {KEY}"

    store.record_call(_call(STATUS_ERROR, error))
    store.save_answer(AnswerRecord("r", "jev", "q1", error=error))

    stored = store.read("SELECT error FROM calls UNION ALL SELECT error FROM answers")
    assert [row["error"] for row in stored] == [f"AuthenticationError: bad key {SECRET_MASK}"] * 2


def test_a_failed_warm_up_does_not_count_as_a_warm_up() -> None:
    """`has_call` only sees `ok` rows, so the first good warm-up is still the run's first."""
    store = _store()
    store.record_call(_call(STATUS_ERROR, "TimeoutError: slow"))
    assert not store.has_call("r", "full_context", "warm_cache")

    store.record_call(_call(STATUS_OK))

    assert store.has_call("r", "full_context", "warm_cache")


def test_insert_rows_replaces_a_row_with_the_same_key_when_asked() -> None:
    """A relaunched judge's verdict overwrites its earlier one."""
    store = _store()
    row = ("r", "jev", "q1", "primary", "opus", "correct", "fine")

    store.insert_rows("verdicts", [row], replace=True)
    store.insert_rows("verdicts", [(*row[:5], "incorrect", "no")], replace=True)

    assert [r["label"] for r in store.read("SELECT label FROM verdicts")] == ["incorrect"]


def test_a_replaced_answer_loses_its_verdicts_and_final_verdict() -> None:
    """The judges graded the old text, so only the other questions keep their verdicts."""
    store = _store()
    for question_id in ("q1", "q2"):
        store.save_answer(AnswerRecord("r", "jev", question_id, error="TimeoutError: slow"))
        store.insert_rows(
            "verdicts", [("r", "jev", question_id, "primary", "opus", "no_answer", "")]
        )
        store.insert_rows("final_verdicts", [("r", "jev", question_id, "error", "error")])

    store.save_answer(AnswerRecord("r", "jev", "q1", answer_text="42"))

    kept = "SELECT question_id FROM verdicts UNION ALL SELECT question_id FROM final_verdicts"
    assert [row["question_id"] for row in store.read(kept)] == ["q2", "q2"]


def test_connect_adds_the_semantic_weight_to_an_older_database(tmp_path: Path) -> None:
    """A run stored before R26 reads 0.5 and connecting again changes nothing."""
    path = tmp_path / "benchmark.sqlite"
    with sqlite3.connect(path) as old:
        old.execute(RUNS_BEFORE_R26)
        old.execute("INSERT INTO runs VALUES ('full', '[\"A\"]', '[\"q1\"]', 'then')")
    connect(path).close()

    store = Store(connect(path))
    store.create_run("swept", RunScope(["A"], ["q1"], 0.85))

    assert store.read_run("full") == RunScope(["A"], ["q1"], 0.5)
    assert store.read_run("swept") == RunScope(["A"], ["q1"], 0.85)
