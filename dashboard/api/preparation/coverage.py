"""Measure every manifest filing from parsed page to chunk, store row, embedding and index."""

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from dashboard.api.corpus_snapshot import CorpusSnapshot
from dashboard.api.preparation.boundaries import (
    BOUNDARY_KINDS,
    count_boundaries,
    sits_at_page_break,
)
from dashboard.api.preparation.models import CorpusTotals, FilingCoverage, TokenBin
from dashboard.api.preparation.trace import count_repeated_table_heads, trace_page
from multirag_eval.corpus.chunking import BREAK_MIN_TOKENS, MIN_TOKENS, TARGET_TOKENS
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.schemas import Chunk, ParsedPage

BIN_WIDTH = 50
HEADING_MARK = "#"
END_AT_HEADING = "heading"
END_AT_PAGE = "page"
END_AT_SIZE = "size"


@dataclass(frozen=True)
class TextFacts:
    """What the files alone say about the chunks; recomputed only for a new snapshot.

    Args:
        untraced_pages: Per filing, the pages whose text is not fully found in its chunks.
        recount_mismatches: Chunks whose stored `tokens` differs from a fresh o200k count.
        text_mismatches: Chunks whose `text` is not `header`, a newline, then `body`.
        repeated_table_heads: Chunks that open with the previous chunk's table header rows.
        boundaries: Chunk boundaries per kind of `boundaries.BOUNDARY_KINDS`.
    """

    untraced_pages: dict[str, list[int]]
    recount_mismatches: list[str]
    text_mismatches: list[str]
    repeated_table_heads: int
    boundaries: dict[str, int]


def measure_text(snapshot: CorpusSnapshot, counter: TokenCounter) -> TextFacts:
    """Trace every page into its chunks and recount every chunk.

    Args:
        snapshot: The corpus files.
        counter: o200k counter.

    Returns:
        The facts that depend only on the files.
    """
    untraced = {
        doc_name: [
            page.page_index
            for page in pages
            if not trace_page(
                page.markdown, snapshot.chunks_on_page(doc_name, page.page_index)
            ).is_complete()
        ]
        for doc_name, pages in snapshot.pages.items()
    }
    chunks = snapshot.all_chunks()
    return TextFacts(
        untraced_pages=untraced,
        recount_mismatches=[c.chunk_id for c in chunks if counter.count(c.text) != c.tokens],
        text_mismatches=[c.chunk_id for c in chunks if c.text != f"{c.header}\n{c.body}"],
        repeated_table_heads=sum(
            count_repeated_table_heads(filing_chunks) for filing_chunks in snapshot.chunks.values()
        ),
        boundaries=_count_corpus_boundaries(snapshot),
    )


def build_filing_rows(
    snapshot: CorpusSnapshot,
    facts: TextFacts,
    gold_pages: dict[str, set[int]],
    embedded: set[str],
    jev_encoded: set[str],
    indexed: set[str] | None,
) -> list[FilingCoverage]:
    """Build one coverage row per manifest filing.

    Args:
        snapshot: The corpus files.
        facts: The text facts of this snapshot.
        gold_pages: Evidence page indexes of the golden questions, per filing.
        embedded: Chunk ids with a stored embedding.
        jev_encoded: Chunk ids with a stored JEV vector.
        indexed: Chunk ids in the LanceDB table, None before it exists.

    Returns:
        The rows in manifest order.
    """
    rows = []
    for filing in snapshot.reference.manifest.filings:
        pages = snapshot.pages[filing.doc_name]
        chunks = snapshot.chunks.get(filing.doc_name, [])
        ids = {chunk.chunk_id for chunk in chunks}
        covered = {page for chunk in chunks for page in range(chunk.page_start, chunk.page_end + 1)}
        gold = gold_pages.get(filing.doc_name, set())
        rows.append(
            FilingCoverage(
                order=filing.order,
                doc_name=filing.doc_name,
                company=filing.company,
                form=filing.form,
                period=filing.period,
                pages=len(pages),
                empty_pages=sum(not page.markdown.strip() for page in pages),
                page_tokens=sum(page.tokens for page in pages),
                block_tokens=filing.tokens,
                chunks=len(chunks),
                chunk_tokens=sum(chunk.tokens for chunk in chunks),
                max_tokens=max((chunk.tokens for chunk in chunks), default=0),
                multi_page_chunks=sum(chunk.page_end > chunk.page_start for chunk in chunks),
                uncovered_pages=[
                    p.page_index
                    for p in pages
                    if p.markdown.strip() and p.page_index not in covered
                ],
                untraced_pages=facts.untraced_pages.get(filing.doc_name, []),
                gold_pages=len(gold),
                gold_pages_covered=len(gold & covered),
                embedded=len(ids & embedded),
                jev_encoded=len(ids & jev_encoded),
                indexed=None if indexed is None else len(ids & indexed),
            )
        )
    return rows


def build_totals(
    snapshot: CorpusSnapshot, facts: TextFacts, rows: Sequence[FilingCoverage]
) -> CorpusTotals:
    """Add up the manifest.

    Args:
        snapshot: The corpus files.
        facts: The text facts of this snapshot.
        rows: The filing rows.

    Returns:
        Totals over the manifest filings.
    """
    tokens = [chunk.tokens for chunk in snapshot.all_chunks()]
    return CorpusTotals(
        filings=len(rows),
        pages=sum(row.pages for row in rows),
        empty_pages=sum(row.empty_pages for row in rows),
        page_tokens=sum(row.page_tokens for row in rows),
        chunks=len(tokens),
        chunk_tokens=sum(tokens),
        median_tokens=statistics.median(tokens) if tokens else 0,
        max_tokens=max(tokens, default=0),
        multi_page_chunks=sum(row.multi_page_chunks for row in rows),
        chunks_over_target=sum(token > TARGET_TOKENS for token in tokens),
        chunks_under_min=sum(token < MIN_TOKENS for token in tokens),
        repeated_table_heads=facts.repeated_table_heads,
        traced_pages=sum(row.pages - len(row.untraced_pages) for row in rows),
        chunk_ends=count_chunk_ends(snapshot),
        boundaries=facts.boundaries,
    )


def count_chunk_ends(snapshot: CorpusSnapshot) -> dict[str, int]:
    """Count why each chunk but a filing's last one closed, judged from the chunk after it.

    Args:
        snapshot: The corpus files.

    Returns:
        Chunks per close reason of `classify_chunk_end`.
    """
    ends = dict.fromkeys((END_AT_HEADING, END_AT_PAGE, END_AT_SIZE), 0)
    for doc_name, chunks in snapshot.chunks.items():
        pages = snapshot.pages.get(doc_name, [])
        for current, following in zip(chunks, chunks[1:], strict=False):
            ends[classify_chunk_end(current, following, pages)] += 1
    return ends


def classify_chunk_end(current: Chunk, following: Chunk, pages: Sequence[ParsedPage]) -> str:
    """Tell why a chunk closed: at a page break or a heading, or on size.

    The chunker closes at a page break or a heading only once the chunk has `BREAK_MIN_TOKENS`;
    a smaller chunk ending there closed because the next block did not fit. The page break comes
    first when a page opens with a heading, and one right after a sentence joined across it still
    counts as a page break.

    Args:
        current: The chunk that closed.
        following: The chunk after it in the same filing.
        pages: The filing's parsed pages in page order.

    Returns:
        `END_AT_PAGE`, `END_AT_HEADING` or `END_AT_SIZE`.
    """
    if current.tokens < BREAK_MIN_TOKENS:
        return END_AT_SIZE
    if sits_at_page_break(current, following, pages):
        return END_AT_PAGE
    if following.body.lstrip().startswith(HEADING_MARK):
        return END_AT_HEADING
    return END_AT_SIZE


def build_histogram(chunks: Sequence[Chunk]) -> list[TokenBin]:
    """Count chunks per `BIN_WIDTH`-token bin, empty bins included.

    Args:
        chunks: The chunks.

    Returns:
        Bins from 0 up to the largest chunk.
    """
    counts: dict[int, int] = {}
    for chunk in chunks:
        start = chunk.tokens // BIN_WIDTH * BIN_WIDTH
        counts[start] = counts.get(start, 0) + 1
    top = max(counts, default=0)
    return [
        TokenBin(start=start, end=start + BIN_WIDTH, chunks=counts.get(start, 0))
        for start in range(0, top + BIN_WIDTH, BIN_WIDTH)
    ]


def _count_corpus_boundaries(snapshot: CorpusSnapshot) -> dict[str, int]:
    """Add up every filing's chunk boundaries per kind."""
    total = Counter(dict.fromkeys(BOUNDARY_KINDS, 0))
    for doc_name, chunks in snapshot.chunks.items():
        total.update(count_boundaries(chunks, snapshot.pages.get(doc_name, [])))
    return dict(total)
