const STATUS_COLORS: Record<string, string> = {
  pass: 'var(--status-good)',
  fail: 'var(--status-critical)',
  pending: 'var(--label-neutral)',
}

/** A check or step state: coloured dot plus words, so colour never carries it alone. */
export function StatusChip({ status, text }: { status: string; text?: string }) {
  return (
    <span className="chip">
      <span className="dot" style={{ background: STATUS_COLORS[status] ?? 'var(--label-neutral)' }} />
      {text ?? status}
    </span>
  )
}
