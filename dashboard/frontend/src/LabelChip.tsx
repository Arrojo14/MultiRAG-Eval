const LABEL_COLORS: Record<string, string> = {
  correct: 'var(--status-good)',
  partially_correct: 'var(--status-warning)',
  incorrect: 'var(--status-critical)',
  no_answer: 'var(--status-serious)',
  disputed: 'var(--label-disputed)',
  error: 'var(--text-primary)',
}
const UNRESOLVED = 'unresolved'

export const FINAL_LABELS = Object.keys(LABEL_COLORS)

/** A coloured dot and the label name; colour never carries the label alone. */
export function LabelChip({ label }: { label: string | null }) {
  const text = label ?? UNRESOLVED
  return (
    <span className="chip">
      <span className="dot" style={{ background: LABEL_COLORS[text] ?? 'var(--label-neutral)' }} />
      {text.replace('_', ' ')}
    </span>
  )
}
