"""FinanceBench questions with their evidence chunks, stored answers and the judging rules."""

import json
from pathlib import Path
from typing import Any

from dashboard.api.corpus_snapshot import CorpusSnapshot
from dashboard.api.errors import NotFoundError
from dashboard.api.preparation.models import (
    Evidence,
    EvidenceChunk,
    JudgingView,
    QuestionExample,
    QuestionSummary,
    ResolutionCase,
    StoredAnswer,
    VerdictView,
)
from dashboard.api.preparation.trace import evidence_word_share
from multirag_eval.evaluation.judging import (
    BATCH_SIZE,
    MAX_REASON_WORDS,
    ROUND_JUDGES,
    SHUFFLE_SEED,
    VERDICT_LABELS,
    read_judge_brief,
    resolve_label,
)
from multirag_eval.evaluation.metrics import FINAL_LABELS
from multirag_eval.store import Store

# (error, opus, sonnet, haiku): one case per resolution method of `resolve_label`.
RESOLUTION_INPUTS = (
    ("APITimeoutError: Request timed out.", None, None, None),
    (None, "correct", "correct", None),
    (None, "correct", "partially_correct", "correct"),
    (None, "correct", "incorrect", "no_answer"),
)


def read_financebench_records(raw_file: Path) -> dict[str, dict[str, Any]]:
    """Read the FinanceBench open-source question file as published.

    The justification and the evidence texts are not part of `schemas.Question`.

    Args:
        raw_file: The local `financebench_open_source.jsonl`.

    Returns:
        Every record keyed by `financebench_id`.
    """
    lines = raw_file.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    return {record["financebench_id"]: record for record in records}


def list_golden_questions(snapshot: CorpusSnapshot, store: Store) -> list[QuestionSummary]:
    """List the manifest's golden questions, those a run asks first.

    Args:
        snapshot: The corpus files.
        store: The benchmark database, for the runs' scopes.

    Returns:
        The manifest questions, each with the runs that ask it.
    """
    runs = _runs_by_question(store)
    questions = snapshot.reference.questions
    summaries = [
        QuestionSummary(
            question_id=question_id,
            company=questions[question_id].company,
            doc_name=questions[question_id].doc_name,
            question=questions[question_id].question,
            run_ids=runs.get(question_id, []),
        )
        for question_id in snapshot.reference.manifest.question_ids
    ]
    return sorted(summaries, key=lambda summary: (not summary.run_ids, summary.question_id))


def build_question_example(
    snapshot: CorpusSnapshot, records: dict[str, dict[str, Any]], store: Store, question_id: str
) -> QuestionExample:
    """Show a golden question, its evidence, the chunks covering it and its stored answers.

    Args:
        snapshot: The corpus files.
        records: FinanceBench records by id.
        store: The benchmark database.
        question_id: The FinanceBench id.

    Returns:
        The example; `answers` is empty until a run has answered the question.

    Raises:
        NotFoundError: If the question is not a golden question of the manifest.
    """
    if question_id not in snapshot.reference.manifest.question_ids or question_id not in records:
        raise NotFoundError(f"question {question_id}")
    record = records[question_id]
    filing = snapshot.filing(record["doc_name"])
    return QuestionExample(
        question_id=question_id,
        company=record["company"],
        doc_name=record["doc_name"],
        form=filing.form,
        period=filing.period,
        question=record["question"],
        golden_answer=record["answer"],
        justification=record.get("justification"),
        question_type=record.get("question_type"),
        question_reasoning=record.get("question_reasoning"),
        evidence=[_evidence(snapshot, item) for item in record["evidence"]],
        answers=_stored_answers(store, question_id),
    )


def build_judging_view(store: Store) -> JudgingView:
    """Describe how answers are judged, from the evaluation code and its packaged judge brief.

    Args:
        store: The benchmark database, for the counts so far.

    Returns:
        Labels, rounds, batch rules, `resolve_label` on one case per method, and the brief.
    """
    return JudgingView(
        verdict_labels=list(VERDICT_LABELS),
        final_labels=list(FINAL_LABELS),
        rounds={name: list(judges) for name, judges in ROUND_JUDGES.items()},
        batch_size=BATCH_SIZE,
        shuffle_seed=SHUFFLE_SEED,
        max_reason_words=MAX_REASON_WORDS,
        resolution_cases=[_resolution_case(*inputs) for inputs in RESOLUTION_INPUTS],
        rubric=read_judge_brief(),
        runs=_count(store, "runs"),
        answers=_count(store, "answers"),
        final_verdicts=_count(store, "final_verdicts"),
    )


def _runs_by_question(store: Store) -> dict[str, list[str]]:
    """Map each question to the runs that ask it."""
    runs: dict[str, list[str]] = {}
    for row in store.read("SELECT run_id FROM runs ORDER BY created_at, run_id"):
        scope = store.read_run(row["run_id"])
        for question_id in scope.question_ids if scope else []:
            runs.setdefault(question_id, []).append(row["run_id"])
    return runs


def _resolution_case(
    error: str | None, opus: str | None, sonnet: str | None, haiku: str | None
) -> ResolutionCase:
    """Run `resolve_label` on one combination of judge labels."""
    label, method = resolve_label(error, opus, sonnet, haiku)
    return ResolutionCase(
        error=error, opus=opus, sonnet=sonnet, haiku=haiku, label=label, method=method
    )


def _evidence(snapshot: CorpusSnapshot, item: dict[str, Any]) -> Evidence:
    """Find the chunks covering one evidence page, scored by shared evidence words."""
    page = item["evidence_page_num"]
    chunks = [
        EvidenceChunk(
            chunk_id=chunk.chunk_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            tokens=chunk.tokens,
            word_share=evidence_word_share(item["evidence_text"], chunk.body),
            header=chunk.header,
            body=chunk.body,
        )
        for chunk in snapshot.chunks_on_page(item["doc_name"], page)
    ]
    return Evidence(page_index=page, evidence_text=item["evidence_text"], chunks=chunks)


def _stored_answers(store: Store, question_id: str) -> list[StoredAnswer]:
    """Read every run's answers to a question, newest run first, with their judging."""
    rows = store.read(
        "SELECT a.run_id, a.arm, a.answer_text, a.error, f.label AS final_label, f.method"
        " FROM answers a JOIN runs r USING (run_id)"
        " LEFT JOIN final_verdicts f USING (run_id, arm, question_id)"
        " WHERE a.question_id = ? ORDER BY r.created_at DESC, a.run_id, a.arm",
        (question_id,),
    )
    return [
        StoredAnswer(
            run_id=row["run_id"],
            arm=row["arm"],
            answer_text=row["answer_text"],
            error=row["error"],
            final_label=row["final_label"],
            method=row["method"],
            verdicts=[
                VerdictView(**dict(verdict))
                for verdict in store.read(
                    "SELECT judge, round, label, reason FROM verdicts"
                    " WHERE run_id = ? AND arm = ? AND question_id = ? ORDER BY round, judge",
                    (row["run_id"], row["arm"], question_id),
                )
            ],
        )
        for row in rows
    ]


def _count(store: Store, table: str) -> int:
    """Count the rows of a benchmark table."""
    return store.read(f"SELECT COUNT(*) FROM {table}")[0][0]
