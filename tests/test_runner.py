"""Tests for the full-context spacing under SubQ's rate limit (R20) and the run weight (R26)."""

import pytest

from multirag_eval.retrieval.lance_index import DEFAULT_SEMANTIC_WEIGHT
from multirag_eval.runner import (
    PACING_MARGIN_SECONDS,
    RATE_LIMIT_WINDOW_SECONDS,
    SUBQ_INPUT_TOKENS_PER_MINUTE,
    full_context_spacing_seconds,
    resolve_semantic_weight,
)
from multirag_eval.store import RunScope

FULL_RUN_REQUEST_TOKENS = 2_784_700
SWEPT = RunScope(["A"], ["q1"], 0.85)


def test_a_request_over_half_the_limit_waits_a_full_window_plus_the_margin() -> None:
    """Only one 2.78M-token request fits in a minute, so starts are 65 s apart."""
    spacing = full_context_spacing_seconds(FULL_RUN_REQUEST_TOKENS)

    assert spacing >= RATE_LIMIT_WINDOW_SECONDS
    assert spacing == RATE_LIMIT_WINDOW_SECONDS + PACING_MARGIN_SECONDS


def test_small_requests_start_several_times_a_minute() -> None:
    """Ten 100k-token requests fit in a minute well under the limit."""
    spacing = full_context_spacing_seconds(100_000)

    assert RATE_LIMIT_WINDOW_SECONDS / spacing >= 5


def test_no_window_ever_holds_more_tokens_than_the_limit() -> None:
    """However large the request, the requests starting within one minute stay under the limit."""
    for tokens in (50_000, 1_000_000, 2_500_001, FULL_RUN_REQUEST_TOKENS, 4_999_999):
        starts_per_window = -(-RATE_LIMIT_WINDOW_SECONDS // full_context_spacing_seconds(tokens))

        assert starts_per_window * tokens <= SUBQ_INPUT_TOKENS_PER_MINUTE


def test_a_new_run_takes_the_flag_or_the_default_weight() -> None:
    """Before the first `run` the flag sets the weight; without it the 0.85 default applies."""
    assert resolve_semantic_weight("new", None, 0.5) == 0.5
    assert resolve_semantic_weight("new", None, None) == DEFAULT_SEMANTIC_WEIGHT == 0.85


def test_a_stored_run_keeps_its_weight() -> None:
    """A later `run` without the flag, or with the same value, uses the stored weight."""
    assert resolve_semantic_weight("swept", SWEPT, None) == 0.85
    assert resolve_semantic_weight("swept", SWEPT, 0.85) == 0.85


def test_another_weight_for_a_stored_run_is_an_error() -> None:
    """Changing the weight mid-run would mix two fusions in one run."""
    with pytest.raises(ValueError, match="semantic weight 0.85"):
        resolve_semantic_weight("swept", SWEPT, 0.5)
