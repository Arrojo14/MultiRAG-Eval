"""The corpus files, loaded once and reloaded only when they change on disk."""

import threading
from dataclasses import dataclass

from dashboard.api.errors import NotFoundError
from multirag_eval.corpus.build import CorpusPaths, read_pages
from multirag_eval.corpus.financebench import (
    DOCUMENTS_PATH,
    QUESTIONS_PATH,
    Document,
    load_documents,
)
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.evaluation.report import Reference, load_reference
from multirag_eval.schemas import Chunk, Filing, ParsedPage


@dataclass(frozen=True)
class CorpusSnapshot:
    """The manifest, golden questions, parsed pages and chunks as they are on disk.

    Args:
        reference: Manifest, its chunks by id and every golden question, as the report reads them.
        documents: FinanceBench document information by doc_name.
        pages: Parsed pages per manifest filing, in page order.
        chunks: Chunks per manifest filing, in chunk order.
    """

    reference: Reference
    documents: dict[str, Document]
    pages: dict[str, list[ParsedPage]]
    chunks: dict[str, list[Chunk]]

    def filing(self, doc_name: str) -> Filing:
        """Return a manifest filing.

        Args:
            doc_name: The filing's FinanceBench name.

        Returns:
            Its manifest entry.

        Raises:
            NotFoundError: If the filing is not in the manifest.
        """
        for filing in self.reference.manifest.filings:
            if filing.doc_name == doc_name:
                return filing
        raise NotFoundError(doc_name)

    def page(self, doc_name: str, page_index: int) -> ParsedPage:
        """Return one parsed page.

        Args:
            doc_name: The filing.
            page_index: 0-based page index.

        Returns:
            The page.

        Raises:
            NotFoundError: If the filing or the page does not exist.
        """
        self.filing(doc_name)
        pages = self.pages[doc_name]
        if not 0 <= page_index < len(pages):
            raise NotFoundError(f"{doc_name} page {page_index}")
        return pages[page_index]

    def chunks_on_page(self, doc_name: str, page_index: int) -> list[Chunk]:
        """Return the chunks whose page span includes a page, in chunk order.

        Args:
            doc_name: The filing.
            page_index: 0-based page index.

        Returns:
            The chunks; empty for an empty page.
        """
        return [
            chunk
            for chunk in self.chunks.get(doc_name, [])
            if chunk.page_start <= page_index <= chunk.page_end
        ]

    def all_chunks(self) -> list[Chunk]:
        """Return every manifest chunk in file order."""
        return list(self.reference.chunks.values())


class CorpusReader:
    """Read the corpus files, keeping the last snapshot until a file's mtime changes.

    Args:
        paths: Corpus file locations.
        counter: o200k counter, for the framing of the context message.
    """

    def __init__(self, paths: CorpusPaths, counter: TokenCounter) -> None:
        self._paths = paths
        self._counter = counter
        self._lock = threading.Lock()
        self._stamp: tuple[float, ...] | None = None
        self._snapshot: CorpusSnapshot | None = None

    def load(self) -> CorpusSnapshot:
        """Return the current snapshot.

        Returns:
            The corpus as it is on disk now.

        Raises:
            NotFoundError: If the manifest, chunks, questions or document file is missing.
        """
        files = [
            self._paths.manifest_file,
            self._paths.chunks_file,
            self._paths.raw_file(QUESTIONS_PATH),
            self._paths.raw_file(DOCUMENTS_PATH),
        ]
        missing = [path.name for path in files if not path.exists()]
        if missing:
            raise NotFoundError(f"corpus not built yet: {', '.join(missing)}")
        stamp = tuple(path.stat().st_mtime for path in files)
        with self._lock:
            if stamp != self._stamp:
                self._snapshot = self._read()
                self._stamp = stamp
            return self._snapshot

    def _read(self) -> CorpusSnapshot:
        """Read every corpus file."""
        reference = load_reference(self._paths, self._counter)
        documents = load_documents(self._paths.raw_file(DOCUMENTS_PATH))
        chunks: dict[str, list[Chunk]] = {f.doc_name: [] for f in reference.manifest.filings}
        for chunk in reference.chunks.values():
            chunks[chunk.doc_name].append(chunk)
        pages = {f.doc_name: read_pages(self._paths, f) for f in reference.manifest.filings}
        return CorpusSnapshot(reference, documents, pages, chunks)
