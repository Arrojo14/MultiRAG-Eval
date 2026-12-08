"""Tests for the pure evaluation metrics."""

import pytest

from multirag_eval.evaluation.metrics import (
    PageSpan,
    break_even_queries,
    hit_at_k,
    is_year_mismatch,
    label_breakdown,
    median,
    nearest_rank_p95,
    paired_bootstrap,
    recall_at_k,
    strict_accuracy,
    wilson_interval,
)


def test_wilson_interval_matches_known_values() -> None:
    """50 successes in 100 give the textbook interval [0.404, 0.596]."""
    low, high = wilson_interval(50, 100)

    assert low == pytest.approx(0.404, abs=0.001)
    assert high == pytest.approx(0.596, abs=0.001)


def test_wilson_interval_stays_inside_unit_range_at_the_edges() -> None:
    """All or no successes still give bounds within [0, 1]."""
    assert wilson_interval(0, 25)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson_interval(25, 25)[1] == pytest.approx(1.0, abs=1e-12)
    assert wilson_interval(0, 25)[1] < 0.2


def test_wilson_interval_of_an_empty_scope_is_zero() -> None:
    """With no questions the interval collapses to zero."""
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_strict_accuracy_counts_only_correct_and_treats_missing_as_wrong() -> None:
    """Missing labels (None) and every other label are not correct."""
    labels = ["correct", "partially_correct", None, "correct"]

    assert strict_accuracy(labels) == 0.5


def test_label_breakdown_gives_each_share_over_the_scope() -> None:
    """Shares cover the six labels plus missing and sum to one."""
    labels = ["correct", "correct", "incorrect", None]

    shares = label_breakdown(labels)

    assert shares["correct"] == 0.5
    assert shares["incorrect"] == 0.25
    assert shares["missing"] == 0.25
    assert shares["disputed"] == 0.0
    assert sum(shares.values()) == pytest.approx(1.0)


def test_paired_bootstrap_is_reproducible_with_its_seed() -> None:
    """Two calls give the same interval; the point estimate is the plain difference."""
    arm_a = [True] * 30 + [False] * 20
    arm_b = [True] * 20 + [False] * 30

    first = paired_bootstrap(arm_a, arm_b)
    second = paired_bootstrap(arm_a, arm_b)

    assert first == second
    assert first.diff == pytest.approx(0.2)
    assert first.ci_low < first.diff < first.ci_high


def test_paired_bootstrap_of_identical_arms_is_zero() -> None:
    """Identical outcomes have a zero difference and a zero-width interval."""
    outcomes = [True, False, True, True]

    result = paired_bootstrap(outcomes, outcomes)

    assert (result.diff, result.ci_low, result.ci_high) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_of_total_dominance_is_one() -> None:
    """One arm always right and the other never gives a difference of one."""
    result = paired_bootstrap([True] * 10, [False] * 10)

    assert (result.diff, result.ci_low, result.ci_high) == (1.0, 1.0, 1.0)


GOLD = {("DOC", 3), ("DOC", 7)}


def test_recall_counts_gold_pages_covered_by_the_top_k() -> None:
    """A chunk covers a gold page when its doc matches and the page is in its span."""
    ranked = [
        PageSpan("OTHER", 0, 9),
        PageSpan("DOC", 2, 3),
        PageSpan("DOC", 8, 9),
        PageSpan("DOC", 7, 7),
    ]

    assert recall_at_k(GOLD, ranked, 1) == 0.0
    assert recall_at_k(GOLD, ranked, 2) == 0.5
    assert recall_at_k(GOLD, ranked, 3) == 0.5
    assert recall_at_k(GOLD, ranked, 4) == 1.0


def test_hit_at_k_needs_one_covered_gold_page() -> None:
    """A hit is any covered gold page within the top k."""
    ranked = [PageSpan("OTHER", 0, 9), PageSpan("DOC", 3, 3)]

    assert hit_at_k(GOLD, ranked, 1) is False
    assert hit_at_k(GOLD, ranked, 2) is True


def test_recall_of_a_question_without_gold_pages_is_zero() -> None:
    """No gold pages means nothing can be covered."""
    assert recall_at_k(set(), [PageSpan("DOC", 0, 9)], 5) == 0.0


def test_nearest_rank_p95_picks_the_ceiling_rank() -> None:
    """p95 of 1..20 is the 19th value; of 1..100 the 95th; of one value that value."""
    assert nearest_rank_p95(list(range(20, 0, -1))) == 19
    assert nearest_rank_p95(list(range(1, 101))) == 95
    assert nearest_rank_p95([4.5]) == 4.5


def test_nearest_rank_p95_of_nothing_is_none() -> None:
    """No values have no percentile."""
    assert nearest_rank_p95([]) is None
    assert median([]) is None


def test_median_averages_the_middle_pair() -> None:
    """An even count gives the mean of the two middle values."""
    assert median([4, 1, 3, 2]) == 2.5


def test_break_even_crossing_is_where_the_cheaper_start_gets_caught() -> None:
    """A: prep 10, 0.5/query; B: prep 2, 1.5/query -> equal at n = 8."""
    assert break_even_queries(10.0, 0.5, 2.0, 1.5) == pytest.approx(8.0)


def test_break_even_is_none_when_the_lines_never_cross_after_zero() -> None:
    """Parallel lines, or a crossing at a negative n, have no crossing point."""
    assert break_even_queries(10.0, 1.0, 2.0, 1.0) is None
    assert break_even_queries(2.0, 0.5, 10.0, 1.5) is None
    assert break_even_queries(2.0, 1.0, 10.0, 0.5) == pytest.approx(16.0)


@pytest.mark.parametrize(
    ("question", "doc_period", "expected"),
    [
        ("What was revenue in FY2021?", 2022, True),
        ("What was revenue in FY2022?", 2022, False),
        ("Compare 2021 and 2022 revenue", 2022, False),
        ("What is the capex?", 2022, False),
        ("Order 120210 units in 2030", 2022, False),
        ("In 2019, 2020 and 2021", 2023, True),
    ],
)
def test_year_mismatch_needs_years_and_none_equal_to_the_filing_period(
    question: str, doc_period: int, expected: bool
) -> None:
    """Only years 2000-2029 not embedded in longer digit runs count."""
    assert is_year_mismatch(question, doc_period) is expected
