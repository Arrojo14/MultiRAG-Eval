/** Payload shapes of the `/api/preparation` routes (dashboard/api/preparation/models.py). */

export interface ChunkingRules {
  parser: string
  tokenizer: string
  target_tokens: number
  min_tokens: number
  break_min_tokens: number
  hard_cap_tokens: number
  section_max_chars: number
  block_separator: string
  overlap_tokens: number
  furniture_max_words: number
  header_example: string
  chunk_id_example: string
  chunk_fields: string[]
}

export interface TokenBin {
  start: number
  end: number
  chunks: number
}

export interface CorpusTotals {
  filings: number
  pages: number
  empty_pages: number
  page_tokens: number
  chunks: number
  chunk_tokens: number
  median_tokens: number
  max_tokens: number
  multi_page_chunks: number
  chunks_over_target: number
  chunks_under_min: number
  repeated_table_heads: number
  traced_pages: number
  chunk_ends: Record<string, number>
  boundaries: Record<string, number>
}

export interface FilingCoverage {
  order: number
  doc_name: string
  company: string
  form: string
  period: string
  pages: number
  empty_pages: number
  page_tokens: number
  block_tokens: number
  chunks: number
  chunk_tokens: number
  max_tokens: number
  multi_page_chunks: number
  uncovered_pages: number[]
  untraced_pages: number[]
  gold_pages: number
  gold_pages_covered: number
  embedded: number
  jev_encoded: number
  indexed: number | null
}

export interface Check {
  name: string
  source: string
  status: 'pass' | 'fail' | 'pending'
  detail: string
}

export interface GuardingTest {
  file: string
  name: string
  summary: string
}

export interface IndexTable {
  name: string
  rows: number
  missing_chunks: number
  extra_rows: number
  has_fts_index: boolean
}

export interface PreparationStep {
  command: string
  paid: boolean
  effect: string
}

export interface IndexStatus {
  store: string
  directory: string
  built: boolean
  table: IndexTable | null
  database_path: string
  scope_chunks: number
  embedded_chunks: number
  jev_encoded_chunks: number
  jev_blocked_chunks: number
  steps: PreparationStep[]
}

export interface PageRef {
  doc_name: string
  page_index: number
}

export interface PreparationOverview {
  rules: ChunkingRules
  totals: CorpusTotals
  histogram: TokenBin[]
  filings: FilingCoverage[]
  checks: Check[]
  tests: GuardingTest[]
  index: IndexStatus
  default_page: PageRef | null
}

export interface ChunkCard {
  chunk_id: string
  ordinal: number
  section: string
  header: string
  body: string
  tokens: number
  page_start: number
  page_end: number
  embedding_text: string
  excerpt_text: string
}

export interface PageSegment {
  start: number
  end: number
  chunk_id: string
}

export interface PageTrace {
  doc_name: string
  company: string
  form: string
  period: string
  page_index: number
  page_count: number
  page_tokens: number
  text: string
  segments: PageSegment[]
  chunks: ChunkCard[]
  characters: number
  traced_characters: number
  has_pdf: boolean
}

export interface ContextRun {
  run_id: string
  filings: number
  block_tokens: number
  estimated_subq_tokens: number
  fits_window: boolean
}

export interface ContextFiling {
  order: number
  doc_name: string
  form: string
  period: string
  pages: number
  block_tokens: number
  question_count: number
  run_ids: string[]
}

export interface FullContextView {
  preamble_example: string
  filing_separator: string
  question_template: string
  system_prompt: string
  runs: ContextRun[]
  filings: ContextFiling[]
  manifest_final: boolean
  subq_ratio: number | null
  ratio_used: number
  trimmed_doc_names: string[]
  total_tokens: number
  budget_tokens: number
  window_limit_tokens: number
  estimated_subq_tokens: number
  head_excerpt: string
  junction_before: string | null
  junction_after: string | null
}

export interface QuestionSummary {
  question_id: string
  company: string
  doc_name: string
  question: string
  run_ids: string[]
}

export interface EvidenceChunk {
  chunk_id: string
  page_start: number
  page_end: number
  tokens: number
  word_share: number
  header: string
  body: string
}

export interface Evidence {
  page_index: number
  evidence_text: string
  chunks: EvidenceChunk[]
}

export interface StoredVerdict {
  judge: string
  round: string
  label: string
  reason: string | null
}

export interface StoredAnswer {
  run_id: string
  arm: string
  answer_text: string | null
  error: string | null
  final_label: string | null
  method: string | null
  verdicts: StoredVerdict[]
}

export interface QuestionExample {
  question_id: string
  company: string
  doc_name: string
  form: string
  period: string
  question: string
  golden_answer: string
  justification: string | null
  question_type: string | null
  question_reasoning: string | null
  evidence: Evidence[]
  answers: StoredAnswer[]
}

export interface ResolutionCase {
  error: string | null
  opus: string | null
  sonnet: string | null
  haiku: string | null
  label: string
  method: string
}

export interface JudgingView {
  verdict_labels: string[]
  final_labels: string[]
  rounds: Record<string, string[]>
  batch_size: number
  shuffle_seed: number
  max_reason_words: number
  resolution_cases: ResolutionCase[]
  rubric: string
  runs: number
  answers: number
  final_verdicts: number
}
