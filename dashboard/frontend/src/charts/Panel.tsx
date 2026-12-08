import type { ReactNode } from 'react'
import { armColor, armName } from '../arms'

interface PanelProps {
  title: string
  subtitle?: string
  note?: ReactNode
  children: ReactNode
}

/** A titled card holding one chart. */
export function Panel({ title, subtitle, note, children }: PanelProps) {
  return (
    <section className="panel">
      <h3>{title}</h3>
      {subtitle && <p className="subtitle">{subtitle}</p>}
      {children}
      {note && <p className="note">{note}</p>}
    </section>
  )
}

interface LegendProps {
  items: { key: string; label: string; color: string; opacity?: number }[]
}

/** A legend of colour swatches. */
export function Legend({ items }: LegendProps) {
  return (
    <div className="legend">
      {items.map((item) => (
        <span className="legend-item" key={item.key}>
          <span className="swatch" style={{ background: item.color, opacity: item.opacity ?? 1 }} />
          {item.label}
        </span>
      ))}
    </div>
  )
}

/** The legend of the arms present in a chart. */
export function ArmLegend({ arms }: { arms: string[] }) {
  return (
    <Legend items={arms.map((arm) => ({ key: arm, label: armName(arm), color: armColor(arm) }))} />
  )
}
