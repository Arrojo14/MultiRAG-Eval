"""Models and names shared by the pipelines: arms, `calls` phases and stages, manifest and chunk."""

from dataclasses import dataclass

from pydantic import BaseModel

# Phases, statuses and stages of the `calls` table: written here once.
PREPARATION = "preparation"
QUERY = "query"
CACHE_REWARM = "cache_rewarm"
STATUS_OK = "ok"
STATUS_BLOCKED = "blocked"
STATUS_ERROR = "error"
WARM_CACHE = "warm_cache"
SUBQ_ANSWER = "subq_answer"
EMBED_SAMPLE = "embed_sample"
EMBED_CHUNKS = "embed_chunks"
EMBED_QUERY = "embed_query"
HYBRID_SEARCH = "hybrid_search"
MINE_PROBE = "mine_probe"
MINE_EMBED = "mine_embed"
MINING_STAGES = (EMBED_SAMPLE, MINE_PROBE, MINE_EMBED)
# `answers.cache_state` of `full_context`.
STATE_WARM = "warm"
STATE_REWARM = "rewarm"

HYBRID_VERTEX = "hybrid_vertex"
FULL_CONTEXT = "full_context"
HYBRID_DECISIONS = "hybrid_decisions"
ARMS = (HYBRID_VERTEX, FULL_CONTEXT, HYBRID_DECISIONS)

MAX_OUTPUT_TOKENS = 64_000


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk's score for a query; higher ranks first.

    Args:
        chunk_id: The chunk.
        score: The score of a search, a rerank or a relevance rating.
    """

    chunk_id: str
    score: float


class Filing(BaseModel, frozen=True):
    """One filing of the manifest.

    Args:
        order: Position in the manifest, which is also the arm-3 context order.
        doc_name: FinanceBench document name.
        company: Company name from the document-info file.
        doc_type: FinanceBench document type (`10k`, `10q`, `8k`, ...).
        form: Display form (`10-K`, `Earnings release`, ...).
        period: Display period, `doc_period` plus ` Q{n}` for quarterly filings.
        doc_period: Fiscal year from the document-info file.
        page_count: PDF pages.
        tokens: o200k count of the rendered filing block.
        question_count: Golden questions that cite this filing.
        density: Questions per token.
    """

    order: int
    doc_name: str
    company: str
    doc_type: str
    form: str
    period: str
    doc_period: int
    page_count: int
    tokens: int
    question_count: int
    density: float


class Manifest(BaseModel):
    """The selected corpus (`benchmark/manifest.json`).

    Args:
        created_at: ISO 8601 creation time.
        source_sha: FinanceBench commit the files came from.
        tokenizer: Local tokenizer name.
        budget_tokens: Token budget the selection respected.
        subq_ratio: Measured SubQ-to-o200k token ratio, once known.
        final: Whether `corpus trim` has finalised the manifest.
        trimmed_doc_names: Filings removed by the window guard.
        total_tokens: Sum of the filings' tokens.
        question_count: Golden questions over the selected filings.
        filings: Selected filings in manifest order.
        question_ids: FinanceBench ids of the selected questions.
    """

    created_at: str
    source_sha: str
    tokenizer: str
    budget_tokens: int
    subq_ratio: float | None = None
    final: bool = False
    trimmed_doc_names: list[str] = []
    total_tokens: int
    question_count: int
    filings: list[Filing]
    question_ids: list[str]


class ParsedPage(BaseModel, frozen=True):
    """One parsed PDF page (`data/parsed/{doc_name}.pages.jsonl`).

    Args:
        doc_name: FinanceBench document name.
        page_index: 0-based PDF page index.
        markdown: Page content as markdown.
        tokens: o200k count of `markdown`.
    """

    doc_name: str
    page_index: int
    markdown: str
    tokens: int


class Chunk(BaseModel, frozen=True):
    """One retrieval chunk (`data/chunks/chunks.jsonl`).

    Args:
        chunk_id: `{doc_name}#{ordinal:04d}`.
        doc_name: FinanceBench document name.
        ordinal: Position of the chunk in its filing.
        company: Company name.
        form: Display form.
        period: Display period.
        section: Nearest section heading.
        page_start: First 0-based page, inclusive.
        page_end: Last 0-based page, inclusive.
        header: Metadata line prepended to the body.
        body: Chunk markdown.
        text: `header`, a newline, then `body`.
        tokens: o200k count of `text`.
    """

    chunk_id: str
    doc_name: str
    ordinal: int
    company: str
    form: str
    period: str
    section: str
    page_start: int
    page_end: int
    header: str
    body: str
    text: str
    tokens: int


class Question(BaseModel, frozen=True):
    """One golden question, as loaded from `data/raw/financebench/`.

    Args:
        question_id: FinanceBench id.
        doc_name: The filing the question is about.
        company: Company name.
        question: Question text.
        golden_answer: Reference answer.
        question_type: FinanceBench question type.
        question_reasoning: FinanceBench reasoning label, when present.
        gold_pages: Distinct `(doc_name, page_index)` evidence pages.
    """

    question_id: str
    doc_name: str
    company: str
    question: str
    golden_answer: str
    question_type: str | None = None
    question_reasoning: str | None = None
    gold_pages: list[tuple[str, int]]
