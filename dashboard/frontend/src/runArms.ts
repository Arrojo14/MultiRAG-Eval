/** Keep arms a run never answered with out of its figures, where they would read as 0.0%. */

import type { CorrectedKey, RunSummary } from './types'

interface ArmRow {
  arm: string
}

interface PairRow {
  a: string
  b: string
}

/** List the answering arms with no stored answer in the run, such as the 4M context window in a sweep run. */
export function unrunArms(summary: RunSummary): Set<string> {
  return new Set(summary.progress.filter((row) => row.stored === 0).map((row) => row.arm))
}

/** Drop every figure and every pair of the unrun arms; progress keeps them, so the run can say what was not run. */
export function summaryOfRunArms(summary: RunSummary, unrun: Set<string>): RunSummary {
  const cost = summary.cost_latency
  return {
    ...summary,
    quality: { ...summary.quality, arms: keepArms(summary.quality.arms, unrun), pairs: keepPairs(summary.quality.pairs, unrun) },
    retrieval: keepArms(summary.retrieval, unrun),
    cost_latency: {
      ...cost,
      preparation: keepArms(cost.preparation, unrun),
      per_query: keepArms(cost.per_query, unrun),
      latency: keepArms(cost.latency, unrun),
      stage_latency: keepArms(cost.stage_latency, unrun),
      year_mismatch: keepArms(cost.year_mismatch, unrun),
      break_even: keepPairs(cost.break_even, unrun),
    },
  }
}

/** Drop the unrun arms' accuracy rows and pairs from the corrected-key results. */
export function correctedKeyOfRunArms(key: CorrectedKey | null, unrun: Set<string>): CorrectedKey | null {
  if (key === null) return null
  return {
    ...key,
    accuracy: keepArms(key.accuracy, unrun),
    pairs_original_key: keepPairs(key.pairs_original_key, unrun),
    pairs_corrected_key: keepPairs(key.pairs_corrected_key, unrun),
  }
}

function keepArms<T extends ArmRow>(rows: T[], unrun: Set<string>): T[] {
  return rows.filter((row) => !unrun.has(row.arm))
}

function keepPairs<T extends PairRow>(rows: T[], unrun: Set<string>): T[] {
  return rows.filter((row) => !unrun.has(row.a) && !unrun.has(row.b))
}
