"""Read where the LanceDB index and the stored vectors stand, without writing to either."""

from collections.abc import Collection
from pathlib import Path

import lancedb
from lancedb.table import Table

from dashboard.api.preparation.models import IndexTable, PreparationStep
from multirag_eval.retrieval.lance_index import TABLE_NAME
from multirag_eval.store import Store

LANCEDB_STORE = (
    "LanceDB (embedded), vector + BM25 full-text, fused with weighted RRF, 90% semantic by default"
)
POPULATE_STEPS = [
    PreparationStep(
        command="uv run multirag-eval prepare [--filings A,B,C]",
        paid=True,
        effect=(
            "Embeds the chunks of those filings (default: the manifest) with gemini-embedding-2 "
            "(3,072 dimensions) into benchmark.sqlite, then rebuilds the LanceDB table chunks "
            "with its BM25 index. Resumable: chunks already embedded are skipped. Corpus-level "
            "calls, with no run. The JEV vectors shown were stored before R21 dropped the JEV "
            "arms."
        ),
    ),
]
_ID_COLUMN = "chunk_id"
_FTS_COLUMN = "text"
_CHUNK_SIDE = "chunk"


def read_jev_chunk_ids(store: Store) -> tuple[set[str], int]:
    """Read which chunks have a JEV vector stored before R21, and how many Decisions blocked.

    Args:
        store: The benchmark database.

    Returns:
        The encoded chunk ids and the number of blocked (neutral) vectors.
    """
    rows = store.read("SELECT item_id FROM jev_vectors WHERE side = ?", (_CHUNK_SIDE,))
    encoded = {row["item_id"] for row in rows}
    blocked = store.read(
        "SELECT COUNT(*) FROM jev_vectors WHERE side = ? AND blocked = 1", (_CHUNK_SIDE,)
    )[0][0]
    return encoded, blocked


def display_directory(directory: Path, root: Path) -> str:
    """Name a directory for the page without the machine's own path.

    Args:
        directory: The directory, usually absolute.
        root: The repository root the page names paths from.

    Returns:
        The path relative to the root, such as `data/lancedb`; the directory's own name when it
        lies outside the root.
    """
    if not directory.is_relative_to(root):
        return directory.name
    return directory.relative_to(root).as_posix()


def read_index_table(
    lancedb_dir: Path, chunk_ids: Collection[str]
) -> tuple[IndexTable | None, set[str]]:
    """Read the chunk table and compare its rows with the manifest's chunks.

    Args:
        lancedb_dir: The LanceDB directory; nothing is opened when it does not exist, because
            connecting would create it.
        chunk_ids: The chunk ids the table should hold.

    Returns:
        The table's status, None when it does not exist, and the chunk ids it holds.
    """
    if not lancedb_dir.exists():
        return None, set()
    db = lancedb.connect(lancedb_dir)
    if TABLE_NAME not in db.table_names():
        return None, set()
    table = db.open_table(TABLE_NAME)
    ids = _read_ids(table)
    expected = set(chunk_ids)
    status = IndexTable(
        name=TABLE_NAME,
        rows=table.count_rows(),
        missing_chunks=len(expected - ids),
        extra_rows=len(ids - expected),
        has_fts_index=any(_FTS_COLUMN in index.columns for index in table.list_indices()),
    )
    return status, ids


def _read_ids(table: Table) -> set[str]:
    """Read only the chunk id column, leaving the vectors on disk."""
    rows = table.count_rows()
    if rows == 0:
        return set()
    scan = table.search().select([_ID_COLUMN]).limit(rows).to_arrow()
    return set(scan.column(_ID_COLUMN).to_pylist())
