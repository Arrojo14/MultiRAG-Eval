"""Assemble the chunking rules, coverage, checks and index status of the corpus."""

import threading

from dashboard.api.corpus_snapshot import CorpusReader, CorpusSnapshot
from dashboard.api.preparation.checks import build_checks, build_index_checks
from dashboard.api.preparation.coverage import (
    TextFacts,
    build_filing_rows,
    build_histogram,
    build_totals,
    measure_text,
)
from dashboard.api.preparation.guarding_tests import list_guarding_tests
from dashboard.api.preparation.index_status import (
    LANCEDB_STORE,
    POPULATE_STEPS,
    display_directory,
    read_index_table,
    read_jev_chunk_ids,
)
from dashboard.api.preparation.models import (
    ChunkingRules,
    IndexStatus,
    PageRef,
    PreparationOverview,
)
from dashboard.api.preparation.sources import PreparationSources
from multirag_eval.corpus.chunking import (
    BLOCK_SEPARATOR,
    BREAK_MIN_TOKENS,
    FURNITURE_MAX_WORDS,
    HARD_CAP_TOKENS,
    MIN_TOKENS,
    SECTION_MAX_CHARS,
    TARGET_TOKENS,
)
from multirag_eval.corpus.tokens import ENCODING_NAME, TokenCounter
from multirag_eval.schemas import Chunk
from multirag_eval.store import Store

PARSER = "pymupdf4llm.to_markdown(path, page_chunks=True): one markdown string per PDF page"
# The chunker never repeats text between neighbouring chunks (corpus/chunking.py).
OVERLAP_TOKENS = 0


class PreparationOverviewBuilder:
    """Build the preparation overview from the files and the read-only benchmark store.

    Args:
        reader: Corpus file reader.
        sources: File locations outside the corpus.
        counter: o200k counter for the recount check.
    """

    def __init__(
        self, reader: CorpusReader, sources: PreparationSources, counter: TokenCounter
    ) -> None:
        self._reader = reader
        self._sources = sources
        self._counter = counter
        self._lock = threading.Lock()
        self._facts_for: CorpusSnapshot | None = None
        self._facts: TextFacts | None = None

    def build(self, store: Store) -> PreparationOverview:
        """Measure the corpus as it is now.

        Args:
            store: The read-only benchmark database, for the embeddings and JEV vectors.

        Returns:
            Rules, totals, token histogram, per-filing coverage, checks, tests and index status.

        Raises:
            NotFoundError: If the corpus files are missing.
        """
        snapshot = self._reader.load()
        facts = self._text_facts(snapshot)
        chunks = snapshot.all_chunks()
        chunk_ids = {chunk.chunk_id for chunk in chunks}
        gold_pages, missing_gold = _read_gold_pages(snapshot)
        embedded = store.read_embedded_chunk_ids() & chunk_ids
        jev_encoded, jev_blocked = read_jev_chunk_ids(store)
        table, indexed = read_index_table(self._sources.lancedb_dir, chunk_ids)
        rows = build_filing_rows(
            snapshot,
            facts,
            gold_pages,
            embedded,
            jev_encoded & chunk_ids,
            indexed if table else None,
        )
        checks = build_checks(snapshot, facts, rows, missing_gold)
        checks += build_index_checks(len(chunks), len(embedded), table)
        return PreparationOverview(
            rules=_rules(chunks),
            totals=build_totals(snapshot, facts, rows),
            histogram=build_histogram(chunks),
            filings=rows,
            checks=checks,
            tests=list_guarding_tests(self._sources.tests_dir),
            index=IndexStatus(
                store=LANCEDB_STORE,
                directory=display_directory(
                    self._sources.lancedb_dir, self._sources.corpus.data_dir.parent
                ),
                built=table is not None,
                table=table,
                database_path="data/benchmark.sqlite",
                scope_chunks=len(chunks),
                embedded_chunks=len(embedded),
                jev_encoded_chunks=len(jev_encoded & chunk_ids),
                jev_blocked_chunks=jev_blocked,
                steps=POPULATE_STEPS,
            ),
            default_page=_default_page(snapshot, gold_pages),
        )

    def _text_facts(self, snapshot: CorpusSnapshot) -> TextFacts:
        """Return the text facts, recomputed only when the snapshot changed."""
        with self._lock:
            if self._facts_for is not snapshot:
                self._facts = measure_text(snapshot, self._counter)
                self._facts_for = snapshot
            return self._facts


def _read_gold_pages(snapshot: CorpusSnapshot) -> tuple[dict[str, set[int]], list[str]]:
    """Read the golden questions' evidence pages, and those missing from the parsed files."""
    questions = snapshot.reference.questions
    gold: dict[str, set[int]] = {}
    missing = []
    for question_id in snapshot.reference.manifest.question_ids:
        for doc_name, page in questions[question_id].gold_pages:
            gold.setdefault(doc_name, set()).add(page)
            if not 0 <= page < len(snapshot.pages.get(doc_name, [])):
                missing.append(f"{question_id}: {doc_name} page {page}")
    return gold, missing


def _rules(chunks: list[Chunk]) -> ChunkingRules:
    """Describe the chunker from its constants, with a real chunk as the example."""
    example = next((chunk for chunk in chunks if chunk.section), chunks[0] if chunks else None)
    return ChunkingRules(
        parser=PARSER,
        tokenizer=ENCODING_NAME,
        target_tokens=TARGET_TOKENS,
        min_tokens=MIN_TOKENS,
        break_min_tokens=BREAK_MIN_TOKENS,
        hard_cap_tokens=HARD_CAP_TOKENS,
        section_max_chars=SECTION_MAX_CHARS,
        block_separator=BLOCK_SEPARATOR,
        overlap_tokens=OVERLAP_TOKENS,
        furniture_max_words=FURNITURE_MAX_WORDS,
        header_example=example.header if example else "",
        chunk_id_example=example.chunk_id if example else "",
        chunk_fields=list(Chunk.model_fields),
    )


def _default_page(snapshot: CorpusSnapshot, gold_pages: dict[str, set[int]]) -> PageRef | None:
    """Pick the evidence page cut into the most chunks, to open the page view on."""
    candidates = [
        (len(snapshot.chunks_on_page(doc_name, page)), doc_name, page)
        for doc_name, pages in gold_pages.items()
        for page in sorted(pages)
    ]
    if not candidates:
        return None
    _, doc_name, page = max(candidates, key=lambda item: (item[0], -item[2]))
    return PageRef(doc_name=doc_name, page_index=page)
