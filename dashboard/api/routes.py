"""The GET routes of the run view."""

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from dashboard.api.corpus_snapshot import CorpusReader
from dashboard.api.corrected_key import build_corrected_key, is_corrected_run
from dashboard.api.read_only_store import ReadOnlyDatabase
from dashboard.api.run_questions import list_questions, question_detail
from dashboard.api.run_summary import build_calls_ledger, build_run_summary
from multirag_eval.store import Store


class RunRow(BaseModel):
    """One run of the run picker (`GET /api/runs`)."""

    run_id: str
    created_at: str
    filings: int
    questions: int
    answers: int


def build_router(database: ReadOnlyDatabase, reader: CorpusReader, judging_dir: Path) -> APIRouter:
    """Build the router of the run view; every route only reads.

    Args:
        database: The read-only benchmark database.
        reader: Corpus file reader, for the manifest, chunks and golden questions.
        judging_dir: Root of the judging files, which tell the corrected-key runs apart.

    Returns:
        The router with every `/api` run route.
    """
    router = APIRouter(prefix="/api")
    ReadStore = Annotated[Store, Depends(database.store)]

    @router.get("/runs")
    def get_runs(store: ReadStore) -> list[RunRow]:
        """List the stand-alone runs, newest first; corrected-key runs show under their run."""
        answers = dict(store.read("SELECT run_id, COUNT(*) FROM answers GROUP BY run_id"))
        rows = store.read("SELECT * FROM runs ORDER BY created_at DESC, run_id")
        return [
            RunRow(
                run_id=row["run_id"],
                created_at=row["created_at"],
                filings=len(json.loads(row["filings_json"])),
                questions=len(json.loads(row["question_ids_json"])),
                answers=answers.get(row["run_id"], 0),
            )
            for row in rows
            if not is_corrected_run(judging_dir, row["run_id"])
        ]

    @router.get("/summary")
    def get_summary(run_id: str, store: ReadStore) -> dict[str, Any]:
        """Give every figure of one run: quality, retrieval, cost, latency and spend."""
        return build_run_summary(store, run_id, reader.load().reference)

    @router.get("/corrected-key")
    def get_corrected_key(run_id: str, store: ReadStore) -> dict[str, Any] | None:
        """Give a run's accuracy under the original and the corrected key; null if it has none."""
        return build_corrected_key(store, judging_dir, run_id)

    @router.get("/calls")
    def get_calls(run_id: str, store: ReadStore) -> list[dict[str, Any]]:
        """Group the calls of one run, and the corpus-level ones, by phase, arm and stage."""
        return build_calls_ledger(store, run_id)

    @router.get("/questions")
    def get_questions(run_id: str, store: ReadStore) -> list[dict[str, Any]]:
        """List the run's questions with each arm's final label."""
        return list_questions(store, run_id, reader.load().reference)

    @router.get("/questions/{question_id}")
    def get_question(question_id: str, run_id: str, store: ReadStore) -> dict[str, Any]:
        """Give one question's answers, judging, retrievals and calls per arm."""
        return question_detail(store, run_id, question_id, reader.load().reference)

    return router
