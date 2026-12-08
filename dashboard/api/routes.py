"""The GET routes of the run view."""

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from dashboard.api.corpus_snapshot import CorpusReader
from dashboard.api.corrected_key import build_corrected_key, is_corrected_run
from dashboard.api.headline import (
    HEADLINE_BASE_RUN,
    HEADLINE_CAPTION,
    HEADLINE_RUN,
    build_headline_calls,
    build_headline_corrected_key,
    build_headline_summary,
    count_headline_answers,
    has_headline_runs,
    headline_question_detail,
    list_headline_questions,
)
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
    semantic_weight: float | None
    caption: str | None = None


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
        """List the headline view when its runs exist, then the stand-alone runs newest first."""
        answers = dict(store.read("SELECT run_id, COUNT(*) FROM answers GROUP BY run_id"))
        rows = store.read("SELECT * FROM runs ORDER BY created_at DESC, run_id")
        runs = [
            RunRow(
                run_id=row["run_id"],
                created_at=row["created_at"],
                filings=len(json.loads(row["filings_json"])),
                questions=len(json.loads(row["question_ids_json"])),
                answers=answers.get(row["run_id"], 0),
                semantic_weight=row["semantic_weight"],
            )
            for row in rows
            if not is_corrected_run(judging_dir, row["run_id"])
        ]
        if not has_headline_runs([run.run_id for run in runs]):
            return runs
        return [_headline_row(runs, count_headline_answers(store)), *runs]

    @router.get("/summary")
    def get_summary(run_id: str, store: ReadStore) -> dict[str, Any]:
        """Give every figure of one run: quality, retrieval, cost, latency and spend."""
        if run_id == HEADLINE_RUN:
            return build_headline_summary(store, reader.load().reference)
        return build_run_summary(store, run_id, reader.load().reference)

    @router.get("/corrected-key")
    def get_corrected_key(run_id: str, store: ReadStore) -> dict[str, Any] | None:
        """Give a run's accuracy under the original and the corrected key; null if it has none."""
        if run_id == HEADLINE_RUN:
            return build_headline_corrected_key(store, judging_dir)
        return build_corrected_key(store, judging_dir, run_id)

    @router.get("/calls")
    def get_calls(run_id: str, store: ReadStore) -> list[dict[str, Any]]:
        """Group the calls of one run, and the corpus-level ones, by phase, arm and stage."""
        if run_id == HEADLINE_RUN:
            return build_headline_calls(store)
        return build_calls_ledger(store, run_id)

    @router.get("/questions")
    def get_questions(run_id: str, store: ReadStore) -> list[dict[str, Any]]:
        """List the run's questions with each arm's final label."""
        if run_id == HEADLINE_RUN:
            return list_headline_questions(store, reader.load().reference)
        return list_questions(store, run_id, reader.load().reference)

    @router.get("/questions/{question_id}")
    def get_question(question_id: str, run_id: str, store: ReadStore) -> dict[str, Any]:
        """Give one question's answers, judging, retrievals and calls per arm."""
        if run_id == HEADLINE_RUN:
            return headline_question_detail(store, question_id, reader.load().reference)
        return question_detail(store, run_id, question_id, reader.load().reference)

    return router


def _headline_row(runs: list[RunRow], answers: int) -> RunRow:
    """Describe the headline view as a run of the picker, scoped like its base run."""
    base = next(run for run in runs if run.run_id == HEADLINE_BASE_RUN)
    return base.model_copy(
        update={
            "run_id": HEADLINE_RUN,
            "answers": answers,
            "semantic_weight": None,
            "caption": HEADLINE_CAPTION,
        }
    )
