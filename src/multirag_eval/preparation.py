"""`prepare`: embed the missing chunks and rebuild the LanceDB table."""

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

from lancedb import DBConnection

from multirag_eval import schemas
from multirag_eval.corpus.build import CorpusPaths, read_manifest, read_manifest_chunks
from multirag_eval.model_calls import GeminiEmbeddings
from multirag_eval.retrieval.lance_index import build_chunk_index
from multirag_eval.schemas import PREPARATION, Chunk
from multirag_eval.store import CallTag, Store

logger = logging.getLogger(__name__)

EMBED_BATCH = 100
POOL_WORKERS = 8
EMBED_CHUNKS_TAG = CallTag(None, schemas.HYBRID_VERTEX, PREPARATION, schemas.EMBED_CHUNKS, None)


def prepare(
    paths: CorpusPaths,
    doc_names: Sequence[str] | None,
    embeddings: GeminiEmbeddings,
    store: Store,
    db: DBConnection,
) -> None:
    """Embed the filings' missing chunks, then rebuild the chunk table.

    Resumable: chunks already embedded are skipped.

    Args:
        paths: Corpus file locations.
        doc_names: The filings to prepare; None for every manifest filing.
        embeddings: Embeds the chunks (stage `embed_chunks`).
        store: Holds the embeddings.
        db: The LanceDB connection whose `chunks` table is replaced.

    Raises:
        ValueError: If a filing is not in the manifest.
        AuthError: If Vertex AI refuses the credentials.
        Exception: The first request that still fails after the SDK's retries.
    """
    manifest_chunks = read_manifest_chunks(paths, read_manifest(paths))
    if unknown := set(doc_names or []) - {chunk.doc_name for chunk in manifest_chunks}:
        raise ValueError(f"not in the manifest: {', '.join(sorted(unknown))}")
    chunks = [c for c in manifest_chunks if doc_names is None or c.doc_name in doc_names]
    embedded = embed_missing(chunks, embeddings, store, EMBED_CHUNKS_TAG)
    vectors = store.read_embeddings()
    indexed = [chunk for chunk in manifest_chunks if chunk.chunk_id in vectors]
    build_chunk_index(db, indexed, vectors)
    logger.info("prepare: embedded %d chunks, indexed %d", embedded, len(indexed))


def embed_missing(
    chunks: Sequence[Chunk], embeddings: GeminiEmbeddings, store: Store, tag: CallTag
) -> int:
    """Embed the chunks without an `embeddings` row, `EMBED_BATCH` per request.

    Args:
        chunks: The chunks wanted.
        embeddings: Embeds one batch per request.
        store: Holds the embeddings; each batch is committed as it completes.
        tag: Where the calls are booked (`embed_chunks` or `embed_sample`).

    Returns:
        How many chunks were embedded.

    Raises:
        AuthError: If Vertex AI refuses the credentials.
        Exception: The first request that still fails after the SDK's retries.
    """
    embedded = store.read_embedded_chunk_ids()
    pending = [chunk for chunk in chunks if chunk.chunk_id not in embedded]
    batches = [
        pending[start : start + EMBED_BATCH] for start in range(0, len(pending), EMBED_BATCH)
    ]
    send_in_pool(
        batches,
        lambda batch: embeddings.embed_chunks(batch, tag),
        lambda batch, vectors: store.save_embeddings(
            {chunk.chunk_id: vector for chunk, vector in zip(batch, vectors, strict=True)}
        ),
    )
    return len(pending)


def send_in_pool[T, R](
    items: Sequence[T], request: Callable[[T], R], commit: Callable[[T, R], None]
) -> None:
    """Send one request per item in the 8-worker pool; this thread commits each result.

    Args:
        items: The request inputs.
        request: Sends one paid request; the SDK does the retrying.
        commit: Stores one item's result as soon as it completes.

    Raises:
        Exception: The first failure, after the queued requests are cancelled and the results of
            those already in flight, and of every one that completed, are committed.
    """
    committed: set[Future] = set()
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        futures = {pool.submit(request, item): item for item in items}
        try:
            for future in as_completed(futures):
                if future.exception() is not None:
                    break
                commit(futures[future], future.result())
                committed.add(future)
        finally:
            # Requests in flight are paid for either way: wait for them and keep their results.
            pool.shutdown(cancel_futures=True)
            for future, item in futures.items():
                if future not in committed and not future.cancelled() and not future.exception():
                    commit(item, future.result())
    for future in futures:
        if not future.cancelled() and (error := future.exception()) is not None:
            raise error
