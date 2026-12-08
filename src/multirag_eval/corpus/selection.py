"""Pure subset selection, round-robin question pick and tail trimming."""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from multirag_eval.corpus.financebench import Document
from multirag_eval.corpus.tokens import ENCODING_NAME
from multirag_eval.schemas import MAX_OUTPUT_TOKENS, Filing, Manifest, Question

BUDGET_TOKENS = 2_800_000
SUBQ_WINDOW_TOKENS = 4_000_000
WINDOW_MARGIN_TOKENS = 136_000
WINDOW_LIMIT_TOKENS = SUBQ_WINDOW_TOKENS - MAX_OUTPUT_TOKENS - WINDOW_MARGIN_TOKENS


@dataclass(frozen=True)
class FilingCandidate:
    """A question-bearing filing measured for selection.

    Args:
        document: The filing's metadata.
        page_count: PDF pages.
        tokens: o200k count of the rendered filing block.
        question_count: Open-set questions about the filing.
    """

    document: Document
    page_count: int
    tokens: int
    question_count: int

    @property
    def density(self) -> float:
        """Return questions per token."""
        return self.question_count / self.tokens


def select_filings(candidates: Sequence[FilingCandidate], budget_tokens: int) -> list[Filing]:
    """Pick filings greedily by question density within a token budget.

    Walks the candidates by `(-density, doc_name)`, adds each one that still fits and skips
    the others.

    Args:
        candidates: Every question-bearing filing.
        budget_tokens: Upper bound on the summed tokens of the picked filings.

    Returns:
        The picked filings in pick order, which is the manifest order.
    """
    ranked = sorted(
        candidates, key=lambda candidate: (-candidate.density, candidate.document.doc_name)
    )
    picked: list[FilingCandidate] = []
    total = 0
    for candidate in ranked:
        if total + candidate.tokens > budget_tokens:
            continue
        picked.append(candidate)
        total += candidate.tokens
    return [_to_filing(order, candidate) for order, candidate in enumerate(picked)]


def build_manifest(
    filings: Sequence[Filing],
    questions: Sequence[Question],
    source_sha: str,
    budget_tokens: int,
    created_at: str,
) -> Manifest:
    """Build the unfinalised manifest over the picked filings.

    Args:
        filings: Picked filings in manifest order.
        questions: Every open-set question.
        source_sha: FinanceBench commit the files came from.
        budget_tokens: The budget the selection respected.
        created_at: ISO 8601 creation time.

    Returns:
        The manifest with `final` false and the golden question ids sorted.
    """
    golden_ids = _golden_ids(filings, questions)
    return Manifest(
        created_at=created_at,
        source_sha=source_sha,
        tokenizer=ENCODING_NAME,
        budget_tokens=budget_tokens,
        total_tokens=sum(filing.tokens for filing in filings),
        question_count=len(golden_ids),
        filings=list(filings),
        question_ids=golden_ids,
    )


def estimate_window_tokens(
    ratio: float, system_tokens: int, context_tokens: int, question_tokens: Iterable[int]
) -> int:
    """Estimate the SubQ tokens of one full-context prompt: the one rule of the window.

    Args:
        ratio: SubQ tokens per o200k token, measured, or `DEFAULT_SUBQ_RATIO` before that.
        system_tokens: o200k tokens of the answer system prompt.
        context_tokens: o200k tokens of the context message.
        question_tokens: o200k tokens of each question message the run may send; the longest
            counts.

    Returns:
        `ceil(ratio x (system + context + longest question))`; `WINDOW_LIMIT_TOKENS` is what it
        must not pass.
    """
    longest = max(question_tokens, default=0)
    return math.ceil(ratio * (system_tokens + context_tokens + longest))


def trim_filings(
    filings: Sequence[Filing], estimate_tokens: Callable[[Sequence[Filing]], int]
) -> list[Filing]:
    """Drop filings from the end of the manifest until the SubQ window estimate fits.

    Args:
        filings: Manifest filings in manifest order.
        estimate_tokens: `estimate_window_tokens` over the given filings and the golden
            questions about them.

    Returns:
        The leading filings whose estimate is at most `WINDOW_LIMIT_TOKENS`.

    Raises:
        ValueError: If not even the first filing fits.
    """
    kept = list(filings)
    while kept and estimate_tokens(kept) > WINDOW_LIMIT_TOKENS:
        kept.pop()
    if not kept:
        raise ValueError("no filing fits the SubQ window at this ratio")
    return kept


def finalise_manifest(
    manifest: Manifest, kept: Sequence[Filing], questions: Sequence[Question], ratio: float
) -> Manifest:
    """Finalise the manifest over the filings the window guard kept.

    Args:
        manifest: The unfinalised manifest.
        kept: Its leading filings that passed `trim_filings`.
        questions: Every open-set question.
        ratio: The measured ratio the trim used.

    Returns:
        The manifest with `final` true, the ratio, the trimmed names and recomputed totals.
    """
    kept_names = {filing.doc_name for filing in kept}
    golden_ids = _golden_ids(kept, questions)
    return manifest.model_copy(
        update={
            "final": True,
            "subq_ratio": ratio,
            "trimmed_doc_names": [
                filing.doc_name for filing in manifest.filings if filing.doc_name not in kept_names
            ],
            "filings": list(kept),
            "total_tokens": sum(filing.tokens for filing in kept),
            "question_count": len(golden_ids),
            "question_ids": golden_ids,
        }
    )


def _golden_ids(filings: Sequence[Filing], questions: Sequence[Question]) -> list[str]:
    """Return the sorted ids of the questions about the given filings."""
    names = {filing.doc_name for filing in filings}
    return sorted(question.question_id for question in questions if question.doc_name in names)


def take_round_robin(
    rotation: Sequence[Filing], questions: Sequence[Question], limit: int
) -> list[str]:
    """Take question ids one filing at a time, each filing's in id order, until `limit`.

    Args:
        rotation: Filings in the order the round-robin visits them.
        questions: Golden questions.
        limit: Number of question ids to take.

    Returns:
        Up to `limit` question ids in pick order.
    """
    queues = [
        sorted(question.question_id for question in questions if question.doc_name == name)
        for name in (filing.doc_name for filing in rotation)
    ]
    taken: list[str] = []
    while len(taken) < limit and any(queues):
        for queue in queues:
            if queue and len(taken) < limit:
                taken.append(queue.pop(0))
    return taken


def _to_filing(order: int, candidate: FilingCandidate) -> Filing:
    """Turn a picked candidate into a manifest filing."""
    document = candidate.document
    return Filing(
        order=order,
        doc_name=document.doc_name,
        company=document.company,
        doc_type=document.doc_type,
        form=document.form,
        period=document.period,
        doc_period=document.doc_period,
        page_count=candidate.page_count,
        tokens=candidate.tokens,
        question_count=candidate.question_count,
        density=candidate.density,
    )
