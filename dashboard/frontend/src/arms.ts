/** Display names and one fixed colour per arm, used by every chart. */

export const ANSWERING_ARMS = [
  'hybrid_vertex',
  'jev',
  'jev_vertex',
  'full_context',
  'hybrid_decisions',
] as const

/** The retrieval-only metric arm: fused ranking, no answers, no cost. */
export const RETRIEVAL_ONLY_ARM = 'jev_bm25'

/** Arms whose code was removed after the full run (R21); their stored results stay. */
export const REMOVED_ARMS: ReadonlySet<string> = new Set(['jev', 'jev_vertex', RETRIEVAL_ONLY_ARM])

const REMOVED_LABEL = 'removed, R21'

export const ARM_ORDER = [...ANSWERING_ARMS, RETRIEVAL_ONLY_ARM] as const

const ARM_NAMES: Record<string, string> = {
  hybrid_vertex: 'Hybrid RAG + Vertex reranker',
  jev: 'Arm 2a JEV',
  jev_vertex: 'Arm 2b JEV + Vertex',
  full_context: '4M context window',
  hybrid_decisions: 'Hybrid RAG + Decisions reranker',
  jev_bm25: 'JEV + BM25 (retrieval only)',
}

const FALLBACK_COLOR = 'var(--text-secondary)'

function armSlot(arm: string): number {
  return ARM_ORDER.indexOf(arm as (typeof ARM_ORDER)[number])
}

/** Return the display name of an arm, the id itself for an unknown arm. */
export function armName(arm: string): string {
  const name = ARM_NAMES[arm] ?? arm
  return REMOVED_ARMS.has(arm) ? `${name} (${REMOVED_LABEL})` : name
}

/** Return the CSS colour of an arm; the same in every chart. */
export function armColor(arm: string): string {
  const slot = armSlot(arm)
  return slot < 0 ? FALLBACK_COLOR : `var(--series-${slot + 1})`
}

/** Sort arm ids into the canonical order, unknown arms last. */
export function sortArms(arms: string[]): string[] {
  const rank = (arm: string) => (armSlot(arm) < 0 ? ARM_ORDER.length : armSlot(arm))
  return [...arms].sort((a, b) => rank(a) - rank(b))
}
