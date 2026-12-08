"""One parsed page with the chunks cut from it, and the original PDF page as an image."""

import pymupdf

from dashboard.api.corpus_snapshot import CorpusSnapshot
from dashboard.api.errors import NotFoundError
from dashboard.api.preparation.models import (
    ChunkCard,
    PageSegmentView,
    PageTraceView,
)
from dashboard.api.preparation.trace import trace_page
from multirag_eval.corpus.build import CorpusPaths
from multirag_eval.model_calls import render_embedding_text, render_excerpt
from multirag_eval.schemas import Chunk

PAGE_IMAGE_DPI = 110
PNG = "png"


def build_page_view(
    snapshot: CorpusSnapshot, paths: CorpusPaths, doc_name: str, page_index: int
) -> PageTraceView:
    """Trace one page into its chunks.

    Args:
        snapshot: The corpus files.
        paths: Corpus file locations, to tell whether the PDF is present.
        doc_name: The filing.
        page_index: 0-based page index.

    Returns:
        The page text, the chunk segments on it and the chunks with the texts the arms send.

    Raises:
        NotFoundError: If the filing or the page does not exist.
    """
    filing = snapshot.filing(doc_name)
    page = snapshot.page(doc_name, page_index)
    chunks = snapshot.chunks_on_page(doc_name, page_index)
    trace = trace_page(page.markdown, chunks)
    return PageTraceView(
        doc_name=doc_name,
        company=filing.company,
        form=filing.form,
        period=filing.period,
        page_index=page_index,
        page_count=len(snapshot.pages[doc_name]),
        page_tokens=page.tokens,
        text=trace.text,
        segments=[
            PageSegmentView(start=s.start, end=s.end, chunk_id=s.chunk_id) for s in trace.segments
        ],
        chunks=[_chunk_card(chunk) for chunk in chunks],
        characters=trace.characters,
        traced_characters=trace.traced_characters,
        has_pdf=paths.pdf_file(doc_name).exists(),
    )


def render_page_png(paths: CorpusPaths, doc_name: str, page_index: int) -> bytes:
    """Render one page of a filing's PDF, locally, as a PNG.

    Args:
        paths: Corpus file locations.
        doc_name: The filing.
        page_index: 0-based page index.

    Returns:
        The PNG bytes.

    Raises:
        NotFoundError: If the PDF or the page does not exist.
    """
    path = paths.pdf_file(doc_name)
    if not path.exists():
        raise NotFoundError(f"{doc_name}.pdf")
    with pymupdf.open(path) as document:
        if not 0 <= page_index < document.page_count:
            raise NotFoundError(f"{doc_name} page {page_index}")
        return document[page_index].get_pixmap(dpi=PAGE_IMAGE_DPI).tobytes(PNG)


def _chunk_card(chunk: Chunk) -> ChunkCard:
    """Describe a chunk with the embedding text and the excerpt SubQ receives."""
    return ChunkCard(
        chunk_id=chunk.chunk_id,
        ordinal=chunk.ordinal,
        section=chunk.section,
        header=chunk.header,
        body=chunk.body,
        tokens=chunk.tokens,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        embedding_text=render_embedding_text(chunk),
        excerpt_text=render_excerpt(chunk),
    )
