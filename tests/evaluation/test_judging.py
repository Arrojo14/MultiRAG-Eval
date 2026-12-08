"""Tests for the judge brief and the final-label resolution of the judging rounds."""

from pathlib import Path

from multirag_eval.evaluation.judging import (
    BATCH_PLACEHOLDER,
    VERDICTS_PLACEHOLDER,
    fill_judge_brief,
    read_judge_brief,
    resolve_label,
)


def test_the_shipped_brief_holds_both_placeholders() -> None:
    """The packaged brief names the batch and the verdict file by placeholder."""
    brief = read_judge_brief()
    assert BATCH_PLACEHOLDER in brief
    assert VERDICTS_PLACEHOLDER in brief


def test_filling_the_brief_replaces_every_placeholder() -> None:
    """Each placeholder, however often it appears, becomes the judge's own path."""
    brief = (
        f"Read {BATCH_PLACEHOLDER}. Write {VERDICTS_PLACEHOLDER}; report {VERDICTS_PLACEHOLDER}."
    )
    batch, verdicts = Path("/j/batch_001.jsonl"), Path("/j/batch_001.opus.verdicts.jsonl")
    assert fill_judge_brief(brief, batch, verdicts) == (
        f"Read {batch}. Write {verdicts}; report {verdicts}."
    )


def test_two_primary_judges_that_agree_give_their_label() -> None:
    """Opus and Sonnet on the same label settle it without the tie-break."""
    assert resolve_label(None, "correct", "correct", None) == ("correct", "agreed")


def test_tiebreak_matching_one_primary_judge_wins_by_majority() -> None:
    """Haiku sides with Sonnet, so Sonnet's label is final."""
    assert resolve_label(None, "correct", "incorrect", "incorrect") == ("incorrect", "majority")


def test_three_different_labels_are_disputed() -> None:
    """Haiku matching neither primary judge leaves the answer disputed."""
    assert resolve_label(None, "correct", "incorrect", "no_answer") == ("disputed", "disputed")


def test_a_failed_answer_is_an_error_whatever_the_judges_said() -> None:
    """An answer with an error is never graded."""
    assert resolve_label("TimeoutError: slow", "correct", "correct", None) == ("error", "error")


def test_a_missing_primary_verdict_falls_back_on_the_tiebreak() -> None:
    """With Opus missing, Haiku matching Sonnet gives a majority; Haiku alone does not."""
    assert resolve_label(None, None, "correct", "correct") == ("correct", "majority")
    assert resolve_label(None, None, None, "correct") == ("disputed", "disputed")
    assert resolve_label(None, None, "correct", None) == ("disputed", "disputed")
