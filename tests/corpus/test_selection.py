"""Tests for greedy subset selection, round-robin question pick and tail trimming."""

from multirag_eval.corpus.financebench import Document
from multirag_eval.corpus.selection import (
    FilingCandidate,
    build_manifest,
    estimate_window_tokens,
    finalise_manifest,
    select_filings,
    take_round_robin,
    trim_filings,
)
from multirag_eval.schemas import Filing, Question


def _candidate(doc_name: str, tokens: int, question_count: int, doc_type: str = "10k"):
    """Build a candidate filing with the given size and question count."""
    document = Document(doc_name=doc_name, company="Acme", doc_type=doc_type, doc_period=2022)
    return FilingCandidate(
        document=document, page_count=10, tokens=tokens, question_count=question_count
    )


def _names(filings) -> list[str]:
    """Return doc_names in order."""
    return [filing.doc_name for filing in filings]


def test_greedy_takes_the_densest_filings_first_and_records_pick_order() -> None:
    """Filings are picked by questions per token, highest first; order is the pick order."""
    candidates = [_candidate("SPARSE", 1000, 1), _candidate("DENSE", 100, 2)]

    filings = select_filings(candidates, budget_tokens=10_000)

    assert _names(filings) == ["DENSE", "SPARSE"]
    assert [filing.order for filing in filings] == [0, 1]
    assert filings[0].density == 0.02


def test_greedy_skips_a_filing_that_does_not_fit_and_continues() -> None:
    """A filing over the remaining budget is skipped; a later smaller one still gets in."""
    candidates = [
        _candidate("A_FIRST", 600, 6),
        _candidate("B_TOO_BIG", 500, 4),
        _candidate("C_SMALL", 300, 1),
    ]

    filings = select_filings(candidates, budget_tokens=1000)

    assert _names(filings) == ["A_FIRST", "C_SMALL"]


def test_greedy_breaks_density_ties_by_doc_name() -> None:
    """Equal density falls back to alphabetical doc_name, whatever the input order."""
    candidates = [_candidate("ZETA", 200, 2), _candidate("ALPHA", 100, 1)]

    filings = select_filings(candidates, budget_tokens=10_000)

    assert _names(filings) == ["ALPHA", "ZETA"]


def test_greedy_accepts_a_filing_that_fills_the_budget_exactly() -> None:
    """The budget is inclusive: landing on it is allowed, one token more is not."""
    candidates = [_candidate("A", 700, 7), _candidate("B", 300, 2), _candidate("C", 1, 0)]

    filings = select_filings(candidates, budget_tokens=1000)

    assert _names(filings) == ["A", "B"]
    assert sum(filing.tokens for filing in filings) == 1000


def _question(question_id: str, doc_name: str) -> Question:
    """Build a question about one filing."""
    return Question(
        question_id=question_id,
        doc_name=doc_name,
        company="Acme",
        question="?",
        golden_answer="!",
        gold_pages=[(doc_name, 0)],
    )


def _manifest(*doc_types: str):
    """Build manifest filings F0, F1, ... with the given doc types, in that order."""
    candidates = [
        _candidate(f"F{index}", 100 * (index + 1), 1, doc_type)
        for index, doc_type in enumerate(doc_types)
    ]
    return select_filings(candidates, budget_tokens=10_000)


def test_round_robin_takes_ids_by_filing_in_rotation_until_five() -> None:
    """Question ids are taken one filing at a time, each filing's in id order."""
    rotation = _manifest("10q", "8k", "10k")
    rotation = [rotation[2], rotation[0], rotation[1]]
    questions = [
        _question("id_05", "F0"),
        _question("id_01", "F0"),
        _question("id_09", "F1"),
        _question("id_03", "F2"),
        _question("id_02", "F2"),
        _question("id_07", "F2"),
        _question("id_99", "OTHER"),
    ]

    picked = take_round_robin(rotation, questions, limit=5)

    assert picked == ["id_02", "id_01", "id_09", "id_03", "id_05"]


def _estimate(ratio: float):
    """Return the window estimate over filings: 100 tokens of prompt and question around them."""

    def estimate(filings) -> int:
        context_tokens = sum(filing.tokens for filing in filings)
        return estimate_window_tokens(ratio, 60, context_tokens, [20, 40, 30])

    return estimate


def _sized_manifest(*tokens: int) -> list[Filing]:
    """Build manifest filings F0, F1, ... of the given sizes, in that order."""
    return [
        Filing(
            order=index,
            doc_name=f"F{index}",
            company="Acme",
            doc_type="10k",
            form="10-K",
            period="2022",
            doc_period=2022,
            page_count=10,
            tokens=size,
            question_count=1,
            density=1 / size,
        )
        for index, size in enumerate(tokens)
    ]


def test_trim_keeps_everything_when_the_estimate_fits() -> None:
    """Nothing is dropped when ratio times the prompt is within 3,800,000."""
    filings = _sized_manifest(1_000_000, 900_000, 800_000)

    assert trim_filings(filings, _estimate(1.3)) == filings


def test_trim_drops_last_filings_until_the_estimate_fits() -> None:
    """Filings leave from the end of the manifest, one at a time, until the estimate fits."""
    filings = _sized_manifest(1_500_000, 1_000_000, 900_000, 200_000)

    kept = trim_filings(filings, _estimate(1.2))

    assert _names(kept) == ["F0", "F1"]


def test_trim_boundary_is_inclusive_after_rounding_up() -> None:
    """ceil(ratio x tokens) equal to 3,800,000 fits; one token more does not."""
    exact = _sized_manifest(1_899_950, 1_899_950)
    over = _sized_manifest(1_899_950, 1_899_951)

    assert _names(trim_filings(exact, _estimate(1.0))) == ["F0", "F1"]
    assert _names(trim_filings(over, _estimate(1.0))) == ["F0"]


def test_manifest_holds_the_golden_questions_of_its_filings_sorted_by_id() -> None:
    """Golden set: every question about a selected filing, by FinanceBench id."""
    filings = _sized_manifest(100, 200)
    questions = [_question("id_2", "F1"), _question("id_9", "OUT"), _question("id_1", "F0")]

    manifest = build_manifest(filings, questions, "sha1", 2_800_000, "2026-12-06T00:00:00Z")

    assert manifest.question_ids == ["id_1", "id_2"]
    assert manifest.question_count == 2
    assert manifest.total_tokens == 300
    assert manifest.final is False
    assert manifest.subq_ratio is None


def test_finalised_manifest_drops_trimmed_filings_and_their_questions() -> None:
    """Finalising records the ratio and the trimmed names and recomputes the totals."""
    filings = _sized_manifest(100, 200, 300)
    questions = [_question("id_1", "F0"), _question("id_2", "F1"), _question("id_3", "F2")]
    manifest = build_manifest(filings, questions, "sha1", 2_800_000, "2026-12-06T00:00:00Z")

    final = finalise_manifest(manifest, filings[:2], questions, 1.07)

    assert final.final is True
    assert final.subq_ratio == 1.07
    assert final.trimmed_doc_names == ["F2"]
    assert _names(final.filings) == ["F0", "F1"]
    assert final.total_tokens == 300
    assert final.question_ids == ["id_1", "id_2"]
    assert final.question_count == 2
    assert final.source_sha == "sha1"


def test_window_estimate_is_the_ratio_times_the_prompt_rounded_up() -> None:
    """The one window rule: ceil(ratio x (system + context + longest question message))."""
    assert estimate_window_tokens(1.5, 100, 1_000, [10, 40, 25]) == 1_710
    assert estimate_window_tokens(1.0, 1, 2, []) == 3
    assert estimate_window_tokens(1.01, 0, 150, [0]) == 152
