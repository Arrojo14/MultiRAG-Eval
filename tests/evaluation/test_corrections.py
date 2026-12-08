"""Tests for the corrected answer key (R22): applying corrections and merging labels."""

from multirag_eval.evaluation.corrections import Correction, apply_corrections, merge_labels
from multirag_eval.schemas import Question

EVIDENCE = {"doc_name": "ACME_2022_10K", "pdf_page": 12, "quote": "Revenue was $5 million."}


def _question(question_id: str, golden_answer: str) -> Question:
    """Build a golden question with the given answer."""
    return Question(
        question_id=question_id,
        doc_name="ACME_2022_10K",
        company="Acme",
        question="What was revenue?",
        golden_answer=golden_answer,
        gold_pages=[("ACME_2022_10K", 11)],
    )


def _correction(question_id: str, corrected_answer: str | None) -> Correction:
    """Build a correction, kept when it has no corrected answer."""
    return Correction(
        question_id=question_id,
        decision="corrected" if corrected_answer else "keep_original",
        original_answer="$4 million",
        corrected_answer=corrected_answer,
        evidence=EVIDENCE,
        reason="The filing states another figure.",
    )


def test_only_corrected_questions_get_the_new_golden_answer() -> None:
    """A corrected answer replaces the golden one; a kept one and the rest stay as they were."""
    questions = {q: _question(q, "$4 million") for q in ("q1", "q2", "q3")}
    corrections = [_correction("q1", "$5 million"), _correction("q2", None)]

    corrected = apply_corrections(questions, corrections)

    assert [corrected[q].golden_answer for q in ("q1", "q2", "q3")] == [
        "$5 million",
        "$4 million",
        "$4 million",
    ]
    assert questions["q1"].golden_answer == "$4 million"


def test_corrected_questions_take_the_corrected_key_label() -> None:
    """Corrected questions take the rescored label, missing counts as None; others keep theirs."""
    original = {"q1": "incorrect", "q2": "incorrect", "q3": "correct", "q4": "incorrect"}
    rescored = {"q1": "correct", "q4": "correct"}

    merged = merge_labels(original, rescored, {"q1", "q2"})

    assert merged == {"q1": "correct", "q2": None, "q3": "correct", "q4": "incorrect"}
