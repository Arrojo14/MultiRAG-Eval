"""Tests for the cost of one call per model."""

import pytest

from multirag_eval.prices import decisions_cost, embedding_cost, subq_cost, vertex_cost


def test_subq_cost_bills_cached_input_at_the_cached_rate() -> None:
    cost = subq_cost(tokens_in=1_000_000, tokens_cached=600_000, tokens_out=2_000)

    assert cost == pytest.approx(0.04 + 0.006 + 0.001)


def test_embedding_cost_bills_input_tokens() -> None:
    assert embedding_cost(tokens_in=50_000) == pytest.approx(0.01)


def test_decisions_cost_bills_input_tokens() -> None:
    assert decisions_cost(tokens_in=3_000) == pytest.approx(0.0003)


@pytest.mark.parametrize(
    ("records", "expected"),
    [(100, 0.001), (101, 0.002), (200, 0.002)],
)
def test_vertex_cost_bills_each_started_hundred_records(records: int, expected: float) -> None:
    assert vertex_cost(records=records) == pytest.approx(expected)
