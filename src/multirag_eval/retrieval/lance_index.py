"""The LanceDB chunk table with its BM25 index, and hybrid search."""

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
        self, vector: Sequence[float], question: str, doc_names: Sequence[str]
    ) -> list[ScoredChunk]:
        """Fuse a cosine vector search and a BM25 search with RRF (k = 60).

        RRF scores tie often, so the fetched hits are sorted by `(-score, chunk_id)` before
        the best `HYBRID_KEEP` are kept.

        Args:
            vector: The question's embedding.
            question: The question text; every golden question parses as an FTS query.
            doc_names: The filings searched.

        Returns:
            The best `HYBRID_KEEP` hits with their RRF score.
        """
        rows = (
            self._table.search(query_type="hybrid")
            .vector(np.asarray(vector, dtype=np.float32))
            .text(question)
            # Cosine carries through only when set after `.text()`.
            .distance_type(DISTANCE_TYPE)
            .where(_filter(doc_names), prefilter=True)
            .rerank(RRFReranker(return_score="all"))
            .limit(HYBRID_FETCH)
            .to_list()
        )
        hits = [ScoredChunk(row["chunk_id"], row["_relevance_score"]) for row in rows]
        return _sort(hits)[:HYBRID_KEEP]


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


def _filter(doc_names: Sequence[str]) -> str:
    """Return the SQL filter that keeps the chunks of these filings."""
    return "doc_name IN ({})".format(", ".join(f"'{name}'" for name in doc_names))


def _sort(hits: list[ScoredChunk]) -> list[ScoredChunk]:
    """Sort hits by `(-score, chunk_id)`."""
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))
