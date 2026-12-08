"""The pass, fail or pending checks that say every filing was chunked and indexed correctly."""

import re
from collections.abc import Sequence

from dashboard.api.corpus_snapshot import CorpusSnapshot
from dashboard.api.preparation.coverage import TextFacts
from dashboard.api.preparation.models import (
    Check,
    CheckStatus,
    FilingCoverage,
    IndexTable,
)
from multirag_eval.corpus.chunking import HARD_CAP_TOKENS

SELECTION_CHECK = "Manifest budget"
CHUNK_GUARD = "Chunker hard cap"
DASHBOARD_CHECK = "Dashboard cross-check, computed now from the files"
INDEX_SOURCE = "Index status, read from data/benchmark.sqlite and data/lancedb"
_CHUNK_ID = re.compile(r"^(?P<doc>.+)#(?P<ordinal>\d{4})$")


def build_checks(
    snapshot: CorpusSnapshot,
    facts: TextFacts,
    rows: Sequence[FilingCoverage],
    missing_gold_pages: Sequence[str],
) -> list[Check]:
    """Run every corpus check on the current files.

    Args:
        snapshot: The corpus files.
        facts: The text facts of this snapshot.
        rows: The filing coverage rows.
        missing_gold_pages: Gold pages that do not exist in their parsed filing.

    Returns:
        The checks in pipeline order.
    """
    manifest = snapshot.reference.manifest
    chunks = snapshot.all_chunks()
    largest = max((chunk.tokens for chunk in chunks), default=0)
    unchunked = [row.doc_name for row in rows if row.chunks == 0]
    uncovered = sum(len(row.uncovered_pages) for row in rows)
    untraced = sum(len(row.untraced_pages) for row in rows)
    gold_total = sum(row.gold_pages for row in rows)
    gold_covered = sum(row.gold_pages_covered for row in rows)
    order_problems = _order_problems(snapshot)
    return [
        _check(
            "Manifest stays within the token budget",
            SELECTION_CHECK,
            manifest.total_tokens <= manifest.budget_tokens,
            f"{manifest.total_tokens:,} of {manifest.budget_tokens:,} o200k tokens",
        ),
        _check(
            "Every gold evidence page exists in its parsed filing",
            DASHBOARD_CHECK,
            not missing_gold_pages,
            "; ".join(missing_gold_pages) or "all evidence pages of the golden questions exist",
        ),
        _check(
            f"No chunk passes the {HARD_CAP_TOKENS}-token hard cap",
            CHUNK_GUARD,
            largest <= HARD_CAP_TOKENS,
            f"largest chunk: {largest} tokens",
        ),
        _check(
            "Every manifest filing has chunks",
            DASHBOARD_CHECK,
            not unchunked,
            _list_or("all filings chunked", unchunked),
        ),
        _check(
            "Chunk ids, ordinals and page spans are in order",
            DASHBOARD_CHECK,
            not order_problems,
            _list_or("ids are doc#0000 upwards, spans never run backwards", order_problems),
        ),
        _check(
            "Stored token counts match a fresh o200k count",
            DASHBOARD_CHECK,
            not facts.recount_mismatches and not facts.text_mismatches,
            f"{len(facts.recount_mismatches)} count and {len(facts.text_mismatches)} text "
            f"mismatches over {len(chunks):,} chunks",
        ),
        _check(
            "Every non-empty page lies inside some chunk's page span",
            DASHBOARD_CHECK,
            uncovered == 0,
            f"{uncovered} uncovered pages",
        ),
        _check(
            "All page text is found in the chunks, in order, once",
            DASHBOARD_CHECK,
            untraced == 0,
            f"{sum(row.pages for row in rows) - untraced:,} of {sum(row.pages for row in rows):,} "
            "pages fully traced",
        ),
        _check(
            "Every gold evidence page is covered by a chunk",
            DASHBOARD_CHECK,
            gold_covered == gold_total,
            f"{gold_covered} of {gold_total} gold pages; a retrieval is a gold hit only "
            "through such a chunk",
        ),
    ]


def build_index_checks(chunk_count: int, embedded: int, table: IndexTable | None) -> list[Check]:
    """Check the stored embeddings and the LanceDB table.

    Args:
        chunk_count: Chunks of the manifest.
        embedded: Of those, the chunks with a stored embedding.
        table: The LanceDB chunk table, None when it is not built.

    Returns:
        A pending check while a step has not run, else pass or fail.
    """
    index_detail = "data/lancedb has no chunks table: `prepare` has not run"
    index_status: CheckStatus = "pending"
    if table is not None:
        complete = table.missing_chunks == 0 and table.extra_rows == 0
        index_status = "pass" if complete and table.has_fts_index else "fail"
        fts_state = "present" if table.has_fts_index else "missing"
        index_detail = (
            f"{table.rows:,} rows, {table.missing_chunks} chunks missing, "
            f"{table.extra_rows} extra, BM25 index {fts_state}"
        )
    return [
        _pending_check("Every chunk has an embedding", embedded, chunk_count, "chunks embedded"),
        Check(
            name="The LanceDB table holds every chunk, with its BM25 index",
            source=INDEX_SOURCE,
            status=index_status,
            detail=index_detail,
        ),
    ]


def _pending_check(name: str, done: int, total: int, unit: str) -> Check:
    """Build a check that stays pending until a paid step has covered every chunk."""
    status: CheckStatus = "pass" if done == total else "pending"
    return Check(
        name=name, source=INDEX_SOURCE, status=status, detail=f"{done:,} of {total:,} {unit}"
    )


def _check(name: str, source: str, passed: bool, detail: str) -> Check:
    """Build a check that has a pass or fail outcome."""
    return Check(name=name, source=source, status="pass" if passed else "fail", detail=detail)


def _order_problems(snapshot: CorpusSnapshot) -> list[str]:
    """List chunks whose id, ordinal or page span breaks the order."""
    problems = []
    for doc_name, chunks in snapshot.chunks.items():
        page_count = len(snapshot.pages.get(doc_name, []))
        for ordinal, chunk in enumerate(chunks):
            match = _CHUNK_ID.match(chunk.chunk_id)
            well_named = match and match["doc"] == doc_name and int(match["ordinal"]) == ordinal
            in_span = 0 <= chunk.page_start <= chunk.page_end < max(page_count, 1)
            follows = ordinal == 0 or chunk.page_start >= chunks[ordinal - 1].page_end
            if not (well_named and chunk.ordinal == ordinal and in_span and follows):
                problems.append(chunk.chunk_id)
    return problems


def _list_or(fallback: str, items: Sequence[str]) -> str:
    """Name up to five items, or say the fallback when there are none."""
    if not items:
        return fallback
    shown = ", ".join(items[:5])
    return f"{shown} and {len(items) - 5} more" if len(items) > 5 else shown
