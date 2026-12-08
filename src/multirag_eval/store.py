"""SQLite store of every model call, run scope, embedding, retrieval and answer."""

import json
import sqlite3
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from multirag_eval.schemas import STATUS_OK

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (                 -- one row per model call [OWNER]
  call_id INTEGER PRIMARY KEY,
  run_id TEXT,                       -- NULL for corpus-level preparation
  arm TEXT NOT NULL,                 -- the arm the call is booked to
  question_id TEXT,                  -- NULL outside the query phase
  phase TEXT NOT NULL CHECK (phase IN ('preparation','query','cache_rewarm')),
  stage TEXT NOT NULL,
  provider TEXT NOT NULL CHECK (provider IN ('subq','google','local')),
  model TEXT NOT NULL,
  items INTEGER NOT NULL,            -- texts embedded, records ranked, else 1
  tokens_in INTEGER, tokens_cached INTEGER, tokens_out INTEGER,
  o200k_tokens INTEGER,              -- local o200k count of the text sent
  cost_usd REAL NOT NULL,            -- 0 for errors and local stages
  duration_ms REAL NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok','blocked','error')),
  error TEXT,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,           -- 'pilot' or 'full'
  filings_json TEXT NOT NULL,        -- doc_names in manifest order
  question_ids_json TEXT NOT NULL,   -- the run's questions
  created_at TEXT NOT NULL,
  semantic_weight REAL NOT NULL DEFAULT 0.5);  -- vector share of the hybrid fusion
CREATE TABLE IF NOT EXISTS embeddings (
  chunk_id TEXT PRIMARY KEY, vector BLOB NOT NULL,   -- float32 little-endian
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jev_vectors (           -- written only before R21 dropped the JEV arms
  side TEXT NOT NULL CHECK (side IN ('chunk','query')),
  run_id TEXT NOT NULL DEFAULT '',   -- '' for chunks; the run for queries
  item_id TEXT NOT NULL,             -- chunk_id or financebench_id
  vector_json TEXT NOT NULL,         -- {"topics": {key: p}, "company": {...}, "fiscal_year": {...}}
  blocked INTEGER NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY (side, run_id, item_id));
CREATE TABLE IF NOT EXISTS answers (
  run_id TEXT NOT NULL, arm TEXT NOT NULL, question_id TEXT NOT NULL,
  answer_text TEXT, finish_reason TEXT, error TEXT,
  e2e_ms REAL, cache_state TEXT,     -- full_context only: 'warm' | 'rewarm'
  created_at TEXT NOT NULL,
  PRIMARY KEY (run_id, arm, question_id));
CREATE TABLE IF NOT EXISTS retrievals (
  run_id TEXT NOT NULL, arm TEXT NOT NULL,          -- arms 1, 2a, 2b, add-on, and 'jev_bm25'
  question_id TEXT NOT NULL,
  stage TEXT NOT NULL CHECK (stage IN ('candidates','context')),
  rank INTEGER NOT NULL, chunk_id TEXT NOT NULL, score REAL, gold_hit INTEGER NOT NULL,
  PRIMARY KEY (run_id, arm, question_id, stage, rank));
CREATE TABLE IF NOT EXISTS verdicts (
  run_id TEXT NOT NULL, arm TEXT NOT NULL, question_id TEXT NOT NULL,
  round TEXT NOT NULL CHECK (round IN ('primary','tiebreak')),
  judge TEXT NOT NULL CHECK (judge IN ('opus','sonnet','haiku')),
  label TEXT NOT NULL CHECK (label IN ('correct','partially_correct','incorrect','no_answer')),
  reason TEXT,
  PRIMARY KEY (run_id, arm, question_id, judge));
CREATE TABLE IF NOT EXISTS final_verdicts (
  run_id TEXT NOT NULL, arm TEXT NOT NULL, question_id TEXT NOT NULL,
  label TEXT NOT NULL CHECK (label IN ('correct','partially_correct','incorrect','no_answer','disputed','error')),
  method TEXT NOT NULL CHECK (method IN ('agreed','majority','disputed','error')),
  PRIMARY KEY (run_id, arm, question_id));
"""  # noqa: E501
# Databases created before the semantic weight lack the column; the published runs used 0.5.
SEMANTIC_WEIGHT_MIGRATION = "ALTER TABLE runs ADD COLUMN semantic_weight REAL NOT NULL DEFAULT 0.5"
VECTOR_DTYPE = "<f4"
SECRET_MASK = "***"

Ranked = tuple[str, float, bool]

_JUDGED_TABLES = ("verdicts", "final_verdicts")


@dataclass(frozen=True)
class CallTag:
    """Where a call is booked in the `calls` table.

    Args:
        run_id: The run, or None for corpus-level preparation.
        arm: The arm the call is booked to.
        phase: `preparation`, `query` or `cache_rewarm`.
        stage: The stage, one of the stage names of `schemas`.
        question_id: The question, or None outside the query phase.
    """

    run_id: str | None
    arm: str
    phase: str
    stage: str
    question_id: str | None


@dataclass(frozen=True)
class CallRecord(CallTag):
    """One model call as booked in the `calls` table: its tag plus what happened.

    Args:
        provider: `subq`, `google` or `local`.
        model: The model, or the local stage's engine.
        items: Texts embedded, records ranked, else 1.
        tokens_in: Input tokens reported by the provider.
        tokens_cached: Cached input tokens reported by SubQ.
        tokens_out: Output tokens reported by the provider.
        o200k_tokens: Local o200k count of the text sent.
        cost_usd: Cost from `prices.py`; 0 for errors and local stages.
        duration_ms: Wall time of the request.
        status: `ok`, `blocked` or `error`.
        error: The error, for a failed call.
    """

    provider: str
    model: str
    items: int
    tokens_in: int | None
    tokens_cached: int | None
    tokens_out: int | None
    o200k_tokens: int | None
    cost_usd: float
    duration_ms: float
    status: str
    error: str | None = None


@dataclass(frozen=True)
class AnswerRecord:
    """One arm's answer to one question, or its error.

    Args:
        run_id: The run.
        arm: The arm.
        question_id: The question.
        answer_text: The answer; None after an error.
        finish_reason: Why generation stopped.
        error: The error of a failed stage, else None.
        e2e_ms: Wall time from the first stage to the stored answer.
        cache_state: `warm` or `rewarm` for `full_context`, else None.
    """

    run_id: str
    arm: str
    question_id: str
    answer_text: str | None = None
    finish_reason: str | None = None
    error: str | None = None
    e2e_ms: float | None = None
    cache_state: str | None = None


@dataclass(frozen=True)
class RunScope:
    """The filings, questions and hybrid fusion weight a run covers.

    Args:
        filings: doc_names in manifest order.
        question_ids: The run's questions in run order.
        semantic_weight: The vector search's share of the hybrid fusion.
    """

    filings: list[str]
    question_ids: list[str]
    semantic_weight: float


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace every secret value in a text with `***`.

    Args:
        text: Any text that may quote a key, such as an SDK error message.
        secrets: The configured key values; empty ones are ignored.

    Returns:
        The text with each secret masked.
    """
    for secret in secrets:
        if secret:
            text = text.replace(secret, SECRET_MASK)
    return text


def connect(path: Path) -> sqlite3.Connection:
    """Open the process's one connection in WAL mode, create the missing tables and columns.

    Args:
        path: The database file; its directory is created when missing.

    Returns:
        A connection that pool threads may share.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(SCHEMA)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
    if "semantic_weight" not in columns:
        with connection:
            connection.execute(SEMANTIC_WEIGHT_MIGRATION)
    return connection


class Store:
    """Reads and writes of the benchmark database; every write commits at once.

    Args:
        connection: The connection from `connect`.
        secrets: The configured key values; they never reach the database, because every
            stored `error` text is masked first.
    """

    def __init__(self, connection: sqlite3.Connection, secrets: Sequence[str] = ()) -> None:
        self._connection = connection
        self._secrets = secrets
        self._lock = threading.Lock()

    def record_call(self, call: CallRecord) -> None:
        """Insert one `calls` row.

        Args:
            call: The call to book.
        """
        self._insert_record("INSERT INTO calls", call)

    def create_run(self, run_id: str, scope: RunScope) -> None:
        """Insert the `runs` row that fixes a run's scope and fusion weight.

        Args:
            run_id: The run name.
            scope: Its filings and questions.

        Raises:
            sqlite3.IntegrityError: If the run already exists.
        """
        row = (
            run_id,
            json.dumps(scope.filings),
            json.dumps(scope.question_ids),
            _now(),
            scope.semantic_weight,
        )
        self.insert_rows("runs", [row])

    def read_run(self, run_id: str) -> RunScope | None:
        """Read a run's stored scope and fusion weight.

        Args:
            run_id: The run name.

        Returns:
            The scope, or None when the run does not exist yet.
        """
        row = self._connection.execute(
            "SELECT filings_json, question_ids_json, semantic_weight FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return RunScope(json.loads(row[0]), json.loads(row[1]), row[2])

    def save_embeddings(self, vectors: Mapping[str, Sequence[float]]) -> None:
        """Insert one `embeddings` row per chunk.

        Args:
            vectors: The embedding per chunk_id.
        """
        created_at = _now()
        rows = [
            (chunk_id, np.asarray(vector, dtype=VECTOR_DTYPE).tobytes(), created_at)
            for chunk_id, vector in vectors.items()
        ]
        self.insert_rows("embeddings", rows)

    def read_embedded_chunk_ids(self) -> set[str]:
        """Return the chunk_ids that have an embedding."""
        rows = self._connection.execute("SELECT chunk_id FROM embeddings").fetchall()
        return {row[0] for row in rows}

    def read_embeddings(self) -> dict[str, np.ndarray]:
        """Return every stored embedding as float32, keyed by chunk_id."""
        rows = self._connection.execute("SELECT chunk_id, vector FROM embeddings").fetchall()
        return {chunk_id: np.frombuffer(blob, dtype=VECTOR_DTYPE) for chunk_id, blob in rows}

    def has_call(self, run_id: str, arm: str, stage: str) -> bool:
        """Tell whether a run has booked a successful call of one arm and stage.

        Args:
            run_id: The run name.
            arm: The arm the call is booked to.
            stage: The stage, one of the stage names of `schemas`.

        Returns:
            True when at least one such `calls` row with status `ok` exists; a failed or
            blocked call does not count.
        """
        row = self._connection.execute(
            "SELECT 1 FROM calls WHERE run_id = ? AND arm = ? AND stage = ? AND status = ? LIMIT 1",
            (run_id, arm, stage, STATUS_OK),
        ).fetchone()
        return row is not None

    def rebook_last_call(self, tag: CallTag, phase: str) -> None:
        """Move the latest `calls` row of a tag's run, arm, question and stage to another phase.

        Args:
            tag: Where the call was booked.
            phase: The new phase, known only from the response (a full-context re-warm).
        """
        self._write(
            "UPDATE calls SET phase = ? WHERE call_id = (SELECT MAX(call_id) FROM calls"
            " WHERE run_id = ? AND arm = ? AND question_id = ? AND stage = ?)",
            [(phase, tag.run_id, tag.arm, tag.question_id, tag.stage)],
        )

    def save_retrievals(
        self, run_id: str, arm: str, question_id: str, stage: str, ranked: Sequence[Ranked]
    ) -> None:
        """Insert or replace the `retrievals` rows of one question's stage, rank 1 first.

        Args:
            run_id: The run name.
            arm: The arm.
            question_id: The question.
            stage: `candidates` or `context`.
            ranked: `(chunk_id, score, gold_hit)` per rank, best first.
        """
        rows = [
            (run_id, arm, question_id, stage, rank, chunk_id, score, int(gold_hit))
            for rank, (chunk_id, score, gold_hit) in enumerate(ranked, start=1)
        ]
        self.insert_rows("retrievals", rows, replace=True)

    def read_retrieval(self, run_id: str, arm: str, question_id: str, stage: str) -> list[str]:
        """Read the chunk_ids of one question's retrieval stage.

        Args:
            run_id: The run name.
            arm: The arm.
            question_id: The question.
            stage: `candidates` or `context`.

        Returns:
            The chunk_ids in rank order; empty when the stage was never stored.
        """
        rows = self._connection.execute(
            "SELECT chunk_id FROM retrievals WHERE run_id = ? AND arm = ? AND question_id = ?"
            " AND stage = ? ORDER BY rank",
            (run_id, arm, question_id, stage),
        ).fetchall()
        return [row[0] for row in rows]

    def save_answer(self, answer: AnswerRecord) -> None:
        """Insert one `answers` row, replacing an earlier one of the same question.

        The question's `verdicts` and `final_verdicts` rows are deleted first: they judged the
        text this answer replaces, so the next judging export picks the answer up again.

        Args:
            answer: The answer or the error.
        """
        key = [(answer.run_id, answer.arm, answer.question_id)]
        for table in _JUDGED_TABLES:
            self._write(
                f"DELETE FROM {table} WHERE run_id = ? AND arm = ? AND question_id = ?", key
            )
        self._insert_record("INSERT OR REPLACE INTO answers", answer)

    def read_answer_errors(self, run_id: str, arm: str) -> dict[str, str | None]:
        """Read the stored answers of one arm.

        Args:
            run_id: The run name.
            arm: The arm.

        Returns:
            The error per answered question_id; None for an answer without error.
        """
        rows = self._connection.execute(
            "SELECT question_id, error FROM answers WHERE run_id = ? AND arm = ?", (run_id, arm)
        ).fetchall()
        return dict(rows)

    def read(self, sql: str, parameters: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """Run a read-only query.

        Args:
            sql: A `SELECT` statement.
            parameters: Its `?` values.

        Returns:
            Every row; unpackable as a tuple and indexable by column name.
        """
        cursor = self._connection.cursor()
        cursor.row_factory = sqlite3.Row
        return cursor.execute(sql, parameters).fetchall()

    def insert_rows(
        self, table: str, rows: Sequence[Sequence[Any]], *, replace: bool = False
    ) -> None:
        """Insert rows given as tuples in the table's column order.

        Args:
            table: A table of the schema (`runs`, `embeddings`, `retrievals`, `verdicts` or
                `final_verdicts`).
            rows: One tuple per row; the table's column count each.
            replace: Whether a row replaces the one with the same primary key, as a relaunched
                judge's verdicts do; else a duplicate raises `sqlite3.IntegrityError`.
        """
        if not rows:
            return
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        placeholders = ", ".join("?" * len(rows[0]))
        self._write(f"{verb} INTO {table} VALUES ({placeholders})", rows)

    def _insert_record(self, statement: str, record: CallRecord | AnswerRecord) -> None:
        """Insert a record and its creation time, masking the keys out of its error text."""
        row = asdict(record) | {"created_at": _now()}
        if row["error"]:
            row["error"] = mask_secrets(row["error"], self._secrets)
        placeholders = ", ".join(f":{column}" for column in row)
        self._write(f"{statement} ({', '.join(row)}) VALUES ({placeholders})", [row])

    def _write(self, sql: str, rows: Sequence[Sequence[Any] | Mapping[str, Any]]) -> None:
        """Run one statement per row under the write lock and commit."""
        with self._lock, self._connection:
            self._connection.executemany(sql, rows)


def _now() -> str:
    """Return the current UTC time in ISO 8601 seconds."""
    return datetime.now(UTC).isoformat(timespec="seconds")
