"""Tests for the weighted RRF fusion of the hybrid search (R26)."""

import lancedb
import numpy as np
import pytest
from lancedb import DBConnection

from multirag_eval.retrieval.lance_index import (
    DISTANCE_TYPE,
    HYBRID_FETCH,
    HYBRID_KEEP,
    RRF_RERANKER_WEIGHT,
    TABLE_NAME,
    ChunkIndex,
    build_chunk_index,
    fuse_weighted_rrf,
)
from multirag_eval.schemas import Chunk

DIMENSIONS = 8
FILINGS = ("ALPHA_2022_10K", "BETA_2022_10K", "GAMMA_2022_10K")
SEARCHED = FILINGS[:2]
CHUNKS_PER_FILING = 30
WORDS = (
    "revenue income margin cash debt equity dividend capex inventory goodwill "
    "lease tax segment guidance operating net gross liquidity"
).split()
QUESTION = "What was the operating margin and net revenue guidance?"
WHERE = "doc_name IN ('ALPHA_2022_10K', 'BETA_2022_10K')"


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> DBConnection:
    """Open a LanceDB directory for the module's chunk table."""
    return lancedb.connect(tmp_path_factory.mktemp("lancedb"))


@pytest.fixture(scope="module")
def index(db: DBConnection) -> ChunkIndex:
    """Build a small chunk table of three filings with seeded vectors and texts."""
    rng = np.random.default_rng(26)
    chunks = [
        _chunk(doc_name, ordinal, " ".join(rng.choice(WORDS, size=12)))
        for doc_name in FILINGS
        for ordinal in range(CHUNKS_PER_FILING)
    ]
    vectors = {chunk.chunk_id: rng.normal(size=DIMENSIONS).tolist() for chunk in chunks}
    return build_chunk_index(db, chunks, vectors)


@pytest.fixture(scope="module")
def query_vector() -> list[float]:
    """Return a fixed query embedding."""
    return np.random.default_rng(7).normal(size=DIMENSIONS).tolist()


def test_equal_weights_give_the_rrf_reranker_top_ten(
    db: DBConnection, index: ChunkIndex, query_vector: list[float]
) -> None:
    """An explicit w = 0.5 runs `RRFReranker`; the Python fusion keeps its top 10, in order."""
    vector_ids, bm25_ids = _search_both(db, query_vector)

    fused = fuse_weighted_rrf(vector_ids, bm25_ids, 0.5)[:HYBRID_KEEP]
    production = index.search_hybrid(query_vector, QUESTION, SEARCHED, RRF_RERANKER_WEIGHT)

    assert len(production) == HYBRID_KEEP
    assert [hit.chunk_id for hit in fused] == [hit.chunk_id for hit in production]


def test_full_semantic_weight_keeps_the_vector_ranking(
    db: DBConnection, index: ChunkIndex, query_vector: list[float]
) -> None:
    """At w = 1 BM25 adds nothing, so the top 10 is the cosine top 10 of the searched filings."""
    vector_ids, _ = _search_both(db, query_vector)

    hits = index.search_hybrid(query_vector, QUESTION, SEARCHED, 1.0)

    assert [hit.chunk_id for hit in hits] == vector_ids[:HYBRID_KEEP]


def test_no_semantic_weight_keeps_the_bm25_ranking(
    db: DBConnection, index: ChunkIndex, query_vector: list[float]
) -> None:
    """At w = 0 the vector search adds nothing, so the top 10 is the BM25 top 10."""
    _, bm25_ids = _search_both(db, query_vector)

    hits = index.search_hybrid(query_vector, QUESTION, SEARCHED, 0.0)

    assert [hit.chunk_id for hit in hits] == bm25_ids[:HYBRID_KEEP]
    assert all(hit.chunk_id.split("#")[0] in SEARCHED for hit in hits)


def test_a_high_semantic_weight_favours_the_vector_list() -> None:
    """At w = 0.85 both vector hits outrank both BM25 hits of the same ranks."""
    fused = fuse_weighted_rrf(["v1", "v2"], ["b1", "b2"], 0.85)

    assert [hit.chunk_id for hit in fused] == ["v1", "v2", "b1", "b2"]
    assert fused[0].score == pytest.approx(0.85 / 61, rel=1e-6)


def test_tied_scores_rank_by_chunk_id() -> None:
    """At w = 0.5 equal ranks in each list tie, and the smaller chunk_id goes first."""
    fused = fuse_weighted_rrf(["v1", "v2"], ["b1", "b2"], 0.5)

    assert [hit.chunk_id for hit in fused] == ["b1", "v1", "b2", "v2"]


def test_a_chunk_in_both_lists_sums_its_weighted_terms() -> None:
    """A chunk found by both searches beats the first hit of either list alone."""
    fused = fuse_weighted_rrf(["a", "both"], ["b", "both"], 0.85)

    assert fused[0].chunk_id == "both"
    assert fused[0].score == pytest.approx(0.85 / 62 + 0.15 / 62, rel=1e-6)


def _chunk(doc_name: str, ordinal: int, body: str) -> Chunk:
    """Build a one-page chunk of a filing."""
    header = f"{doc_name} p{ordinal}"
    return Chunk(
        chunk_id=f"{doc_name}#{ordinal:04d}",
        doc_name=doc_name,
        ordinal=ordinal,
        company=doc_name.split("_")[0],
        form="10-K",
        period="2022",
        section="",
        page_start=ordinal,
        page_end=ordinal,
        header=header,
        body=body,
        text=f"{header}\n{body}",
        tokens=len(body.split()),
    )


def _search_both(db: DBConnection, query_vector: list[float]) -> tuple[list[str], list[str]]:
    """Run the plain vector and BM25 searches over the searched filings, best first."""
    table = db.open_table(TABLE_NAME)
    vector_rows = (
        table.search(np.asarray(query_vector, dtype=np.float32), query_type="vector")
        .distance_type(DISTANCE_TYPE)
        .where(WHERE, prefilter=True)
        .limit(HYBRID_FETCH)
        .to_list()
    )
    bm25_rows = (
        table.search(QUESTION, query_type="fts")
        .where(WHERE, prefilter=True)
        .limit(HYBRID_FETCH)
        .to_list()
    )
    return [r["chunk_id"] for r in vector_rows], [r["chunk_id"] for r in bm25_rows]
