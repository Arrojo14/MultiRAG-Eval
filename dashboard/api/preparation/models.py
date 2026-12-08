"""Payload shapes of the `/api/preparation` routes."""

from typing import Literal

from pydantic import BaseModel

CheckStatus = Literal["pass", "fail", "pending"]


class ChunkingRules(BaseModel):
    """The chunker's rules, read from the code constants."""

    parser: str
    tokenizer: str
    target_tokens: int
    min_tokens: int
    break_min_tokens: int
    hard_cap_tokens: int
    section_max_chars: int
    block_separator: str
    overlap_tokens: int
    furniture_max_words: int
    header_example: str
    chunk_id_example: str
    chunk_fields: list[str]


class TokenBin(BaseModel):
    """Chunks whose token count lies in `[start, end)`."""

    start: int
    end: int
    chunks: int


class CorpusTotals(BaseModel):
    """Counts over the whole manifest."""

    filings: int
    pages: int
    empty_pages: int
    page_tokens: int
    chunks: int
    chunk_tokens: int
    median_tokens: float
    max_tokens: int
    multi_page_chunks: int
    chunks_over_target: int
    chunks_under_min: int
    repeated_table_heads: int
    traced_pages: int
    chunk_ends: dict[str, int]
    boundaries: dict[str, int]


class FilingCoverage(BaseModel):
    """One filing's pages, chunks and how far it got towards the index."""

    order: int
    doc_name: str
    company: str
    form: str
    period: str
    pages: int
    empty_pages: int
    page_tokens: int
    block_tokens: int
    chunks: int
    chunk_tokens: int
    max_tokens: int
    multi_page_chunks: int
    uncovered_pages: list[int]
    untraced_pages: list[int]
    gold_pages: int
    gold_pages_covered: int
    embedded: int
    jev_encoded: int
    indexed: int | None


class Check(BaseModel):
    """One check computed from the files now."""

    name: str
    source: str
    status: CheckStatus
    detail: str


class GuardingTest(BaseModel):
    """A test that guards chunking, rendering, selection or retrieval, read from the suite."""

    file: str
    name: str
    summary: str


class IndexTable(BaseModel):
    """The LanceDB chunk table."""

    name: str
    rows: int
    missing_chunks: int
    extra_rows: int
    has_fts_index: bool


class PreparationStep(BaseModel):
    """A command that fills the index."""

    command: str
    paid: bool
    effect: str


class IndexStatus(BaseModel):
    """Where the vector stores stand."""

    store: str
    directory: str
    built: bool
    table: IndexTable | None
    database_path: str
    scope_chunks: int
    embedded_chunks: int
    jev_encoded_chunks: int
    jev_blocked_chunks: int
    steps: list[PreparationStep]


class PageRef(BaseModel):
    """A page of a filing."""

    doc_name: str
    page_index: int


class PreparationOverview(BaseModel):
    """`GET /api/preparation/overview`."""

    rules: ChunkingRules
    totals: CorpusTotals
    histogram: list[TokenBin]
    filings: list[FilingCoverage]
    checks: list[Check]
    tests: list[GuardingTest]
    index: IndexStatus
    default_page: PageRef | None


class ChunkCard(BaseModel):
    """One chunk, with the exact texts the arms send for it."""

    chunk_id: str
    ordinal: int
    section: str
    header: str
    body: str
    tokens: int
    page_start: int
    page_end: int
    embedding_text: str
    excerpt_text: str


class PageSegmentView(BaseModel):
    """Characters `[start, end)` of the page text held by one chunk."""

    start: int
    end: int
    chunk_id: str


class PageTraceView(BaseModel):
    """`GET /api/preparation/pages/{doc_name}/{page_index}`."""

    doc_name: str
    company: str
    form: str
    period: str
    page_index: int
    page_count: int
    page_tokens: int
    text: str
    segments: list[PageSegmentView]
    chunks: list[ChunkCard]
    characters: int
    traced_characters: int
    has_pdf: bool


class ContextRun(BaseModel):
    """The context message of one run, which holds the run's filings in manifest order."""

    run_id: str
    filings: int
    block_tokens: int
    estimated_subq_tokens: int
    fits_window: bool


class ContextFiling(BaseModel):
    """A manifest filing, in context order."""

    order: int
    doc_name: str
    form: str
    period: str
    pages: int
    block_tokens: int
    question_count: int
    run_ids: list[str]


class FullContextView(BaseModel):
    """`GET /api/preparation/full-context`."""

    preamble_example: str
    filing_separator: str
    question_template: str
    system_prompt: str
    runs: list[ContextRun]
    filings: list[ContextFiling]
    manifest_final: bool
    subq_ratio: float | None
    ratio_used: float
    trimmed_doc_names: list[str]
    total_tokens: int
    budget_tokens: int
    window_limit_tokens: int
    estimated_subq_tokens: int
    head_excerpt: str
    junction_before: str | None
    junction_after: str | None


class QuestionSummary(BaseModel):
    """A golden question in the example picker."""

    question_id: str
    company: str
    doc_name: str
    question: str
    run_ids: list[str]


class EvidenceChunk(BaseModel):
    """A chunk whose page span covers an evidence page."""

    chunk_id: str
    page_start: int
    page_end: int
    tokens: int
    word_share: float
    header: str
    body: str


class Evidence(BaseModel):
    """One FinanceBench evidence item and the chunks covering its page."""

    page_index: int
    evidence_text: str
    chunks: list[EvidenceChunk]


class VerdictView(BaseModel):
    """One judge's label."""

    judge: str
    round: str
    label: str
    reason: str | None


class StoredAnswer(BaseModel):
    """An answer stored in `benchmark.sqlite`, with its judging so far."""

    run_id: str
    arm: str
    answer_text: str | None
    error: str | None
    final_label: str | None
    method: str | None
    verdicts: list[VerdictView]


class QuestionExample(BaseModel):
    """`GET /api/preparation/questions/{question_id}`."""

    question_id: str
    company: str
    doc_name: str
    form: str
    period: str
    question: str
    golden_answer: str
    justification: str | None
    question_type: str | None
    question_reasoning: str | None
    evidence: list[Evidence]
    answers: list[StoredAnswer]


class ResolutionCase(BaseModel):
    """`resolve_label` applied to one combination of judge labels."""

    error: str | None
    opus: str | None
    sonnet: str | None
    haiku: str | None
    label: str
    method: str


class JudgingView(BaseModel):
    """`GET /api/preparation/judging`."""

    verdict_labels: list[str]
    final_labels: list[str]
    rounds: dict[str, list[str]]
    batch_size: int
    shuffle_seed: int
    max_reason_words: int
    resolution_cases: list[ResolutionCase]
    rubric: str
    runs: int
    answers: int
    final_verdicts: int
