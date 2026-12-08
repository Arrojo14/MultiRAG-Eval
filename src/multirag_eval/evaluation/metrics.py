"""Pure metrics: recall, accuracy, Wilson, bootstrap, percentiles, break-even."""

import math
import re
import statistics
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

FINAL_LABELS = ("correct", "partially_correct", "incorrect", "no_answer", "disputed", "error")
MISSING_LABEL = "missing"
WILSON_Z = 1.96
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 7
P95_PERCENT = 95
_PERCENT = 100
_LOWER_PERCENTILE = 2.5
_UPPER_PERCENTILE = 97.5
_YEAR_PATTERN = re.compile(r"(?<!\d)(20[0-2]\d)(?!\d)")


@dataclass(frozen=True)
class PageSpan:
    """The pages a retrieved chunk covers.

    Args:
        doc_name: FinanceBench document name.
        page_start: First 0-based page, inclusive.
        page_end: Last 0-based page, inclusive.
    """

    doc_name: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class BootstrapResult:
    """A paired accuracy difference with its percentile interval.

    Args:
        diff: Accuracy of arm A minus accuracy of arm B on the real sample.
        ci_low: Lower bound of the 95% interval.
        ci_high: Upper bound of the 95% interval.
    """

    diff: float
    ci_low: float
    ci_high: float


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Compute the 95% Wilson score interval of a proportion.

    Args:
        successes: Count of successes.
        total: Count of trials.

    Returns:
        The lower and upper bounds, both 0.0 when there are no trials.
    """
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    z_squared = WILSON_Z**2
    denominator = 1 + z_squared / total
    centre = (proportion + z_squared / (2 * total)) / denominator
    spread = (
        WILSON_Z
        * math.sqrt(proportion * (1 - proportion) / total + z_squared / (4 * total**2))
        / denominator
    )
    return max(0.0, centre - spread), min(1.0, centre + spread)


def strict_accuracy(labels: Sequence[str | None]) -> float:
    """Share of questions whose final label is `correct`.

    Args:
        labels: One final label per scope question; None for a missing answer.

    Returns:
        The share, 0.0 for an empty scope.
    """
    if not labels:
        return 0.0
    return labels.count("correct") / len(labels)


def label_breakdown(labels: Sequence[str | None]) -> dict[str, float]:
    """Share of each final label over the scope, with a bucket for missing labels.

    Args:
        labels: One final label per scope question; None for a missing answer.

    Returns:
        A share per final label plus `missing`; all zero for an empty scope.
    """
    total = max(len(labels), 1)
    shares = {label: labels.count(label) / total for label in FINAL_LABELS}
    shares[MISSING_LABEL] = labels.count(None) / total
    return shares


def paired_bootstrap(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> BootstrapResult:
    """Bootstrap the accuracy difference of two arms over the same questions.

    Args:
        correct_a: Per question, whether arm A was correct.
        correct_b: Per question, in the same order, whether arm B was correct.

    Returns:
        The difference and its 95% percentile interval over 10,000 seeded resamples.
    """
    outcomes_a = np.asarray(correct_a, dtype=float)
    outcomes_b = np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(0, len(outcomes_a), size=(BOOTSTRAP_RESAMPLES, len(outcomes_a)))
    differences = outcomes_a[sample].mean(axis=1) - outcomes_b[sample].mean(axis=1)
    low, high = np.percentile(differences, [_LOWER_PERCENTILE, _UPPER_PERCENTILE])
    return BootstrapResult(float(outcomes_a.mean() - outcomes_b.mean()), float(low), float(high))


def chunk_covers_gold(gold_pages: Collection[tuple[str, int]], chunk: PageSpan) -> bool:
    """Tell whether a chunk covers at least one gold page.

    Args:
        gold_pages: The question's `(doc_name, page_index)` evidence pages.
        chunk: The pages the chunk spans.

    Returns:
        True when some gold page lies in the chunk's document and page span.
    """
    return any(
        doc_name == chunk.doc_name and chunk.page_start <= page <= chunk.page_end
        for doc_name, page in gold_pages
    )


def recall_at_k(
    gold_pages: Collection[tuple[str, int]], ranked: Sequence[PageSpan], k: int
) -> float:
    """Share of gold pages covered by any of the top k chunks.

    Args:
        gold_pages: The question's evidence pages.
        ranked: Retrieved chunks in rank order.
        k: Depth.

    Returns:
        The share, 0.0 when the question has no gold pages.
    """
    if not gold_pages:
        return 0.0
    top = ranked[:k]
    covered = {page for page in gold_pages if any(chunk_covers_gold([page], c) for c in top)}
    return len(covered) / len(gold_pages)


def hit_at_k(gold_pages: Collection[tuple[str, int]], ranked: Sequence[PageSpan], k: int) -> bool:
    """Tell whether any of the top k chunks covers a gold page.

    Args:
        gold_pages: The question's evidence pages.
        ranked: Retrieved chunks in rank order.
        k: Depth.

    Returns:
        True when at least one gold page is covered.
    """
    return any(chunk_covers_gold(gold_pages, chunk) for chunk in ranked[:k])


def median(values: Sequence[float]) -> float | None:
    """Median of the values, or None when there are none."""
    return statistics.median(values) if values else None


def nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the ceil(0.95 n)-th smallest value.

    Args:
        values: Samples in any order.

    Returns:
        The percentile, or None when there are no samples.
    """
    if not values:
        return None
    rank = -(-P95_PERCENT * len(values) // _PERCENT)
    return sorted(values)[rank - 1]


def break_even_queries(
    prep_a: float, per_query_a: float, prep_b: float, per_query_b: float
) -> float | None:
    """Query count at which the total costs of arms A and B are equal.

    Args:
        prep_a: Preparation cost of arm A.
        per_query_a: Per-query cost of arm A.
        prep_b: Preparation cost of arm B.
        per_query_b: Per-query cost of arm B.

    Returns:
        `(prep_A - prep_B) / (perq_B - perq_A)` when positive, else None.
    """
    slope = per_query_b - per_query_a
    if slope == 0:
        return None
    crossing = (prep_a - prep_b) / slope
    return crossing if crossing > 0 else None


def is_year_mismatch(question: str, doc_period: int) -> bool:
    """Tell whether a question names years but none is its filing's period.

    Args:
        question: Question text.
        doc_period: Fiscal year of the question's filing.

    Returns:
        True when the text has a year from 2000 to 2029 and none equals `doc_period`.
    """
    years = {int(year) for year in _YEAR_PATTERN.findall(question)}
    return bool(years) and doc_period not in years
