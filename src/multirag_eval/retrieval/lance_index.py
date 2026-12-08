"""The LanceDB chunk table with its BM25 index, and hybrid search with weighted RRF."""

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
import pyarrow as pa
from lancedb import DBConnection
from lancedb.index import FTS
from lancedb.rerankers import RRFReranker
from lancedb.table import Table

from multirag_eval.schemas import Chunk, ScoredChunk

TABLE_NAME = "chunks"
HYBRID_FETCH = 20
HYBRID_KEEP = 10
RRF_K = 60
DEFAULT_SEMANTIC_WEIGHT = 0.85
RRF_RERANKER_WEIGHT = 0.5
DISTANCE_TYPE = "cosine"

_FTS_COLUMN = "text"


class ChunkIndex:
    """Hybrid search over the chunk table, restricted to some filings.

    Args:
        table: The table built by `build_chunk_index`.
    """

    def __init__(self, table: Table) -> None:
        self._table = table

    def search_hybrid(
        self,
        vector: Sequence[float],
        question: str,
        doc_names: Sequence[str],
        semantic_weight: float,
    ) -> list[ScoredChunk]:
        """Fuse a cosine vector search and a BM25 search with RRF (k = 60), weighted.

        The equal weight `RRF_RERANKER_WEIGHT` runs LanceDB's own `RRFReranker`, the path of
        the published runs; any other weight fuses the two searches with `fuse_weighted_rrf`.
        RRF scores tie often, so the fused hits are sorted by `(-score, chunk_id)` before the
        best `HYBRID_KEEP` are kept.

        Args:
            vector: The question's embedding.
            question: The question text; every golden question parses as an FTS query.
            doc_names: The filings searched.
            semantic_weight: The vector search's share of the fusion, in [0, 1]; BM25 gets the
                rest.

        Returns:
            The best `HYBRID_KEEP` hits with their fused score.
        """
        if semantic_weight == RRF_RERANKER_WEIGHT:
            return self._search_rrf_reranker(vector, question, doc_names)
        where = _filter(doc_names)
        vector_ids = self._search_vector(vector, where)
        bm25_ids = self._search_bm25(question, where)
        return fuse_weighted_rrf(vector_ids, bm25_ids, semantic_weight)[:HYBRID_KEEP]

    def _search_rrf_reranker(
        self, vector: Sequence[float], question: str, doc_names: Sequence[str]
    ) -> list[ScoredChunk]:
        """Search hybrid with LanceDB's equal-weight `RRFReranker`."""
        rows = (
            self._table.search(query_type="hybrid")
            .vector(_as_query_vector(vector))
            .text(question)
            # Cosine carries through only when set after `.text()`.
            .distance_type(DISTANCE_TYPE)
            .where(_filter(doc_names), prefilter=True)
            .rerank(RRFReranker(K=RRF_K, return_score="all"))
            .limit(HYBRID_FETCH)
            .to_list()
        )
        hits = [ScoredChunk(row["chunk_id"], row["_relevance_score"]) for row in rows]
        return _sort(hits)[:HYBRID_KEEP]

    def _search_vector(self, vector: Sequence[float], where: str) -> list[str]:
        """Return the chunk_ids of the `HYBRID_FETCH` nearest chunks by cosine, best first."""
        rows = (
            self._table.search(_as_query_vector(vector), query_type="vector")
            .distance_type(DISTANCE_TYPE)
            .where(where, prefilter=True)
            .select(["chunk_id"])
            .limit(HYBRID_FETCH)
            .to_list()
        )
        return [row["chunk_id"] for row in rows]

    def _search_bm25(self, question: str, where: str) -> list[str]:
        """Return the chunk_ids of the `HYBRID_FETCH` best BM25 matches, best first."""
        rows = (
            self._table.search(question, query_type="fts")
            .where(where, prefilter=True)
            .select(["chunk_id"])
            .limit(HYBRID_FETCH)
            .to_list()
        )
        return [row["chunk_id"] for row in rows]


def fuse_weighted_rrf(
    vector_ids: Sequence[str], bm25_ids: Sequence[str], semantic_weight: float
) -> list[ScoredChunk]:
    """Fuse two ranked lists with weighted RRF.

    A chunk scores `w / (k + rank_vector) + (1 - w) / (k + rank_bm25)` with 1-based ranks,
    summed over the lists it appears in. Scores are rounded to float32, as `RRFReranker`
    stores them, so equal weights order chunks exactly as LanceDB does.

    Args:
        vector_ids: chunk_ids of the vector search, best first.
        bm25_ids: chunk_ids of the BM25 search, best first.
        semantic_weight: `w`, the vector list's share, in [0, 1].

    Returns:
        Every chunk of either list, sorted by `(-score, chunk_id)`.
    """
    scores: dict[str, float] = defaultdict(float)
    for weight, ids in ((semantic_weight, vector_ids), (1 - semantic_weight, bm25_ids)):
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] += weight / (RRF_K + rank)
    return _sort(
        [ScoredChunk(chunk_id, float(np.float32(score))) for chunk_id, score in scores.items()]
    )


def build_chunk_index(
    db: DBConnection, chunks: Sequence[Chunk], vectors: Mapping[str, Sequence[float]]
) -> ChunkIndex:
    """Replace the chunk table with these chunks, then build its BM25 index.

    Args:
        db: The LanceDB connection.
        chunks: The rows; each needs a vector.
        vectors: The embedding per chunk_id.

    Returns:
        The index over the new table.

    Raises:
        KeyError: If a chunk has no vector.
    """
    matrix = np.asarray([vectors[chunk.chunk_id] for chunk in chunks], dtype=np.float32)
    schema = pa.schema(
        [
            ("chunk_id", pa.string()),
            ("doc_name", pa.string()),
            ("page_start", pa.int32()),
            ("page_end", pa.int32()),
            ("header", pa.string()),
            ("body", pa.string()),
            ("text", pa.string()),
            ("vector", pa.list_(pa.float32(), matrix.shape[1])),
        ]
    )
    columns = {name: [getattr(chunk, name) for chunk in chunks] for name in schema.names[:-1]} | {
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(matrix.ravel()), matrix.shape[1])
    }
    table = db.create_table(
        TABLE_NAME, data=pa.table(columns, schema=schema), schema=schema, mode="overwrite"
    )
    table.create_index(_FTS_COLUMN, config=FTS(with_position=True), replace=True)
    return ChunkIndex(table)


def open_chunk_index(db: DBConnection) -> ChunkIndex:
    """Open the chunk table that `prepare` built.

    Args:
        db: The LanceDB connection.

    Returns:
        The index over the existing table.

    Raises:
        ValueError: If the table does not exist yet.
    """
    return ChunkIndex(db.open_table(TABLE_NAME))


def _as_query_vector(vector: Sequence[float]) -> np.ndarray:
    """Return the query embedding as the table's float32."""
    return np.asarray(vector, dtype=np.float32)


def _filter(doc_names: Sequence[str]) -> str:
    """Return the SQL filter that keeps the chunks of these filings."""
    return "doc_name IN ({})".format(", ".join(f"'{name}'" for name in doc_names))


def _sort(hits: list[ScoredChunk]) -> list[ScoredChunk]:
    """Sort hits by `(-score, chunk_id)`."""
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))
