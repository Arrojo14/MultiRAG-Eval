"""Tests for the spacing of full-context questions under SubQ's tokens-per-minute limit (R20)."""

from multirag_eval.runner import (
    PACING_MARGIN_SECONDS,
    RATE_LIMIT_WINDOW_SECONDS,
    SUBQ_INPUT_TOKENS_PER_MINUTE,
    full_context_spacing_seconds,
)

FULL_RUN_REQUEST_TOKENS = 2_784_700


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
