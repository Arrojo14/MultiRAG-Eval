"""The `corpus` steps: fetch, parse, select, chunk and trim over the corpus files."""

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from multirag_eval.corpus import financebench, selection
from multirag_eval.corpus.chunking import chunk_filing
from multirag_eval.corpus.financebench import Document, FinanceBenchSource
from multirag_eval.corpus.parsing import parse_pdf
from multirag_eval.corpus.rendering import render_context_message, render_filing
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.schemas import Chunk, Filing, Manifest, ParsedPage, Question

logger = logging.getLogger(__name__)

PARSE_WORKERS = 4
SOURCE_FILE = "source.json"


@dataclass
class CorpusPaths:
    """Where every corpus file lives.

    Args:
        data_dir: Ignored data directory.
        benchmark_dir: Tracked artefact directory.

    Attributes:
        chunks_file: `chunks.jsonl`.
        manifest_file: `benchmark/manifest.json`.
    """

    data_dir: Path
    benchmark_dir: Path
    chunks_file: Path = field(init=False)
    manifest_file: Path = field(init=False)

    def __post_init__(self) -> None:
        self.chunks_file = self.data_dir / "chunks" / "chunks.jsonl"
        self.manifest_file = self.benchmark_dir / "manifest.json"

    def raw_file(self, repo_path: str) -> Path:
        """Return the local copy of a FinanceBench `data/` file, or of `source.json`."""
        return self.data_dir / "raw" / "financebench" / Path(repo_path).name

    def pdf_file(self, doc_name: str) -> Path:
        """Return the local PDF of a filing."""
        return self.data_dir / "raw" / "pdfs" / f"{doc_name}.pdf"

    def pages_file(self, doc_name: str) -> Path:
        """Return the parsed pages file of a filing."""
        return self.data_dir / "parsed" / f"{doc_name}.pages.jsonl"


def build_corpus(paths: CorpusPaths, source: FinanceBenchSource, counter: TokenCounter) -> None:
    """Run fetch, parse, select and chunk, skipping each step whose output exists.

    Args:
        paths: Corpus file locations.
        source: FinanceBench client, used only when a file is missing.
        counter: o200k counter.

    Raises:
        requests.RequestException: If a download still fails after its retries.
    """
    _fetch(paths, source)
    _parse(paths, counter)
    if paths.manifest_file.exists():
        logger.info("select: skipped, %s exists", paths.manifest_file)
    else:
        _select(paths, counter)
    if paths.chunks_file.exists():
        logger.info("chunk: skipped, %s exists", paths.chunks_file)
    else:
        _chunk(paths, counter)


def trim_corpus(
    paths: CorpusPaths,
    counter: TokenCounter,
    ratio: float,
    system_prompt: str,
    question_message: Callable[[str], str],
) -> list[str]:
    """Drop manifest filings until the SubQ window estimate fits, then finalise the manifest.

    Args:
        paths: Corpus file locations.
        counter: o200k counter.
        ratio: Measured SubQ-to-o200k token ratio.
        system_prompt: The answer system prompt.
        question_message: Builds the question message from a question's text.

    Returns:
        The trimmed doc_names, possibly none.

    Raises:
        ValueError: If not even the first manifest filing fits the window.
    """
    documents, questions = _read_metadata(paths)
    manifest = read_manifest(paths)
    blocks = {
        filing.doc_name: render_filing(documents[filing.doc_name], read_pages(paths, filing))
        for filing in manifest.filings
    }

    def estimate_tokens(filings: Sequence[Filing]) -> int:
        """Estimate the window tokens of the prompt over the given filings."""
        names = {filing.doc_name for filing in filings}
        context = render_context_message([blocks[filing.doc_name] for filing in filings])
        return selection.estimate_window_tokens(
            ratio,
            counter.count(system_prompt),
            counter.count(context),
            (counter.count(question_message(q.question)) for q in questions if q.doc_name in names),
        )

    kept = selection.trim_filings(manifest.filings, estimate_tokens)
    final = selection.finalise_manifest(manifest, kept, questions, ratio)
    write_json(paths.manifest_file, final.model_dump())
    return final.trimmed_doc_names


def _fetch(paths: CorpusPaths, source: FinanceBenchSource) -> None:
    """Download the metadata and every missing PDF at the pinned commit, unless all exist."""
    metadata = (financebench.QUESTIONS_PATH, financebench.DOCUMENTS_PATH)
    if all(paths.raw_file(repo_path).exists() for repo_path in metadata) and all(
        _is_pdf(paths.pdf_file(name)) for name in _question_doc_names(paths)
    ):
        logger.info("fetch: skipped, metadata and every PDF present")
        return
    sha = _pin_source_sha(paths, source)
    for repo_path in metadata:
        source.download(sha, repo_path, paths.raw_file(repo_path))
    for name in _question_doc_names(paths):
        if not _is_pdf(paths.pdf_file(name)):
            source.download(sha, financebench.PDF_PATH.format(doc_name=name), paths.pdf_file(name))
    logger.info("fetch: done")


def _parse(paths: CorpusPaths, counter: TokenCounter) -> None:
    """Parse every PDF without a pages file, in worker processes."""
    pending = [name for name in _question_doc_names(paths) if not paths.pages_file(name).exists()]
    if not pending:
        logger.info("parse: skipped, every pages file present")
        return
    with ProcessPoolExecutor(max_workers=PARSE_WORKERS) as pool:
        parsed = pool.map(parse_pdf, [paths.pdf_file(name) for name in pending])
        for name, markdowns in zip(pending, parsed, strict=True):
            pages = [
                ParsedPage(doc_name=name, page_index=i, markdown=text, tokens=counter.count(text))
                for i, text in enumerate(markdowns)
            ]
            _write_jsonl(paths.pages_file(name), pages)
    logger.info("parse: parsed %d filings", len(pending))


def _select(paths: CorpusPaths, counter: TokenCounter) -> None:
    """Measure every question-bearing filing and write the unfinalised manifest."""
    documents, questions = _read_metadata(paths)
    counts = Counter(question.doc_name for question in questions)
    candidates = []
    for name, question_count in sorted(counts.items()):
        document = documents[name]
        pages = read_pages(paths, document)
        tokens = counter.count(render_filing(document, pages))
        candidates.append(selection.FilingCandidate(document, len(pages), tokens, question_count))
    filings = selection.select_filings(candidates, selection.BUDGET_TOKENS)
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    sha = json.loads(paths.raw_file(SOURCE_FILE).read_text(encoding="utf-8"))["sha"]
    manifest = selection.build_manifest(
        filings, questions, sha, selection.BUDGET_TOKENS, created_at
    )
    write_json(paths.manifest_file, manifest.model_dump())
    logger.info("select: %d filings, %d questions", len(filings), manifest.question_count)


def _chunk(paths: CorpusPaths, counter: TokenCounter) -> None:
    """Chunk every manifest filing into `chunks.jsonl`."""
    documents, _ = _read_metadata(paths)
    chunks = [
        chunk
        for filing in read_manifest(paths).filings
        for chunk in chunk_filing(read_pages(paths, filing), documents[filing.doc_name], counter)
    ]
    _write_jsonl(paths.chunks_file, chunks)
    logger.info("chunk: wrote %d chunks", len(chunks))


def _pin_source_sha(paths: CorpusPaths, source: FinanceBenchSource) -> str:
    """Reuse the pinned commit, or resolve the head commit and pin it in `source.json`."""
    source_file = paths.raw_file(SOURCE_FILE)
    if source_file.exists():
        return json.loads(source_file.read_text(encoding="utf-8"))["sha"]
    sha = source.resolve_head_sha()
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    write_json(source_file, {"repo": financebench.REPO, "sha": sha, "fetched_at": fetched_at})
    return sha


def _is_pdf(path: Path) -> bool:
    """Tell whether a file exists and starts with the PDF magic bytes."""
    if not path.exists():
        return False
    with path.open("rb") as file:
        return file.read(len(financebench.PDF_MAGIC)) == financebench.PDF_MAGIC


def _question_doc_names(paths: CorpusPaths) -> list[str]:
    """Return the sorted doc_names that carry at least one question."""
    questions = financebench.load_questions(paths.raw_file(financebench.QUESTIONS_PATH))
    return sorted({question.doc_name for question in questions})


def _read_metadata(paths: CorpusPaths) -> tuple[dict[str, Document], list[Question]]:
    """Read the documents keyed by doc_name and the questions sorted by id."""
    documents = financebench.load_documents(paths.raw_file(financebench.DOCUMENTS_PATH))
    return documents, financebench.load_questions(paths.raw_file(financebench.QUESTIONS_PATH))


def read_manifest(paths: CorpusPaths) -> Manifest:
    """Read `benchmark/manifest.json`.

    Args:
        paths: Corpus file locations.

    Returns:
        The manifest.
    """
    return Manifest.model_validate_json(paths.manifest_file.read_text(encoding="utf-8"))


def read_manifest_chunks(paths: CorpusPaths, manifest: Manifest) -> list[Chunk]:
    """Read the chunks of the manifest filings; a trim leaves extra chunks in the file.

    Args:
        paths: Corpus file locations.
        manifest: The manifest whose filings are kept.

    Returns:
        The chunks in file order.
    """
    doc_names = {filing.doc_name for filing in manifest.filings}
    lines = paths.chunks_file.read_text(encoding="utf-8").splitlines()
    return [chunk for chunk in map(Chunk.model_validate_json, lines) if chunk.doc_name in doc_names]


def read_pages(paths: CorpusPaths, filing: Filing | Document) -> list[ParsedPage]:
    """Read a filing's parsed pages.

    Args:
        paths: Corpus file locations.
        filing: The filing or its document.

    Returns:
        The pages in page order.
    """
    lines = paths.pages_file(filing.doc_name).read_text(encoding="utf-8").splitlines()
    return [ParsedPage.model_validate_json(line) for line in lines]


def _write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    """Write one JSON line per record, atomically."""
    _write_atomically(path, "".join(f"{record.model_dump_json()}\n" for record in records))


def write_json(path: Path, payload: Any) -> None:
    """Write indented JSON with sorted keys atomically.

    Args:
        path: The file; its directory is created when missing.
        payload: A JSON-serialisable value.
    """
    _write_atomically(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_atomically(path: Path, text: str) -> None:
    """Write to a temporary sibling and rename it over the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.part")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
