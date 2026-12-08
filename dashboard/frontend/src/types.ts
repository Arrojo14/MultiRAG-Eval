/** Payload shapes of the dashboard API (dashboard/api/routes.py and evaluation/report.py). */

export interface RunRow {
  run_id: string
  created_at: string
  filings: number
  questions: number
  answers: number
  /** The vector share of the hybrid fusion; null for the headline view. */
  semantic_weight: number | null
  /** Set only on the headline view, which takes each arm from its best run. */
  caption: string | null
}

export interface QualityArm {
  arm: string
  accuracy_share: number
  ci_low_share: number
  ci_high_share: number
  correct_share: number
  partially_correct_share: number
  incorrect_share: number
  no_answer_share: number
  disputed_share: number
  error_share: number
  missing_share: number
  judges_agree_share: number | null
}

export interface PairedDifference {
  a: string
  b: string
  diff_share: number
  ci_low_share: number
  ci_high_share: number
}

export interface Quality {
  note: string
  judges_agree_share: number | null
  tiebreak_verdicts: number
  disputed: number
  arms: QualityArm[]
  pairs: PairedDifference[]
}

export interface RetrievalRow {
  arm: string
  n: number
  recall_at_10_share: number | null
  hit_at_10_share: number | null
  recall_at_5_share: number | null
  hit_at_5_share: number | null
}

export interface PreparationRow {
  arm: string
  preparation_usd: number
  attributed_embed_sample_usd: number | null
}

export interface PerQueryRow {
  arm: string
  per_query_usd: number
  subq_usd: number
  google_usd: number
}

export interface LatencyRow {
  arm: string
  warm_n: number
  median_ms: number | null
  p95_ms: number | null
}

export interface StageLatencyRow {
  arm: string
  stage: string
  median_ms: number | null
}

export interface FullContextLine {
  cold_call_ms: number | null
  cold_call_usd: number | null
  rewarm_count: number
  rewarm_usd: number
}

export interface BreakEvenRow {
  a: string
  b: string
  queries: number | null
}

export interface YearMismatchRow {
  arm: string
  subset: 'year_mismatch' | 'others'
  n: number
  accuracy_share: number | null
  recall_at_10_share: number | null
}

export interface BlockedRow {
  stage: string
  total: number
  blocked: number
  blocked_share: number
}

export interface CostLatency {
  preparation_note: string
  full_context: FullContextLine
  preparation: PreparationRow[]
  per_query: PerQueryRow[]
  latency: LatencyRow[]
  stage_latency: StageLatencyRow[]
  break_even: BreakEvenRow[]
  blocked_decisions: BlockedRow[]
  year_mismatch: YearMismatchRow[]
}

export interface ProviderSpend {
  provider: string
  total_usd: number
  budget_usd: number
  mining_usd: number
  corpus_preparation_usd: number
  rewarms_usd: number
}

export interface RunSpend {
  provider: string
  run: string
  run_usd: number
}

export interface ProjectionItem {
  item: string
  provider: string
  formula: string
  projected_usd: number
}

export interface ProjectionTotal {
  provider: string
  spent_usd: number
  projected_usd: number
  total_usd: number
  budget_usd: number
  worst_case_total_usd: number
}

export interface ProjectionStep {
  step: string
  formula: string
  minutes: number
}

export interface Projection {
  inputs: Record<string, number>
  items: ProjectionItem[]
  totals: ProjectionTotal[]
  wall_time: ProjectionStep[]
}

export interface Progress {
  arm: string
  stored: number
  failed: number
}

export interface RunSummary {
  run_id: string
  question_count: number
  quality: Quality
  retrieval: RetrievalRow[]
  cost_latency: CostLatency
  spend: { providers: ProviderSpend[]; runs: RunSpend[] }
  projection?: Projection
  filings: string[]
  progress: Progress[]
  price_table_date: string
}

export interface CallsGroup {
  scope: string
  phase: string
  arm: string
  stage: string
  provider: string
  model: string
  calls: number
  ok: number
  blocked: number
  errors: number
  items: number
  tokens_in: number
  tokens_cached: number
  tokens_out: number
  o200k_tokens: number
  cost_usd: number
  median_ms: number
  total_ms: number
}

export interface QuestionRow {
  question_id: string
  company: string
  question: string
  labels: Record<string, string | null>
}

export interface RetrievedChunk {
  rank: number
  chunk_id: string
  doc_name: string
  pages: [number, number]
  score: number | null
  gold_hit: boolean
  header: string
  body: string
}

export interface CallDetail {
  stage: string
  provider: string
  model: string
  phase: string
  items: number
  tokens_in: number | null
  tokens_cached: number | null
  tokens_out: number | null
  o200k_tokens: number | null
  cost_usd: number
  duration_ms: number
  status: string
  error: string | null
  inherited: boolean
}

export interface Verdict {
  judge: string
  round: string
  label: string
  reason: string | null
}

export interface ArmAnswerDetail {
  answer_text: string | null
  finish_reason: string | null
  error: string | null
  cache_state: string | null
  final_label: string | null
  method: string | null
  verdicts: Verdict[]
  retrievals: Record<'candidates' | 'context', RetrievedChunk[]>
  calls: CallDetail[]
  e2e_ms: number | null
  cost_usd: number
}

export interface QuestionDetail {
  question: string
  golden_answer: string
  gold_pages: [string, number][]
  arms: Record<string, ArmAnswerDetail>
}

export interface CorrectedAccuracy {
  arm: string
  n: number
  original_accuracy_share: number
  original_ci_low_share: number
  original_ci_high_share: number
  corrected_accuracy_share: number
  corrected_ci_low_share: number
  corrected_ci_high_share: number
}

export interface Adjudication {
  question_id: string
  decision: 'keep_original' | 'corrected'
  original_answer: string
  corrected_answer: string | null
  evidence: string
  reason: string
  [armLabel: `${string}_original` | `${string}_corrected`]: string | null
}

/** `GET /api/corrected-key`: the R22 corrected answer key against the original one. */
export interface CorrectedKey {
  run_id: string
  corrected_run: string
  caveat: string
  headline_caveat: string
  accuracy: CorrectedAccuracy[]
  pairs_original_key: PairedDifference[]
  pairs_corrected_key: PairedDifference[]
  adjudication: Adjudication[]
}
