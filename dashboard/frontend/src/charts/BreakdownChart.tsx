import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { armName } from '../arms'
import { pct } from '../format'
import type { QualityArm } from '../types'
import { Legend } from './Panel'

/** Final-label colours: status colours for the verdicts, neutrals for the rest. */
const LABEL_STYLES: { label: string; text: string; color: string }[] = [
  { label: 'correct', text: 'Correct', color: 'var(--status-good)' },
  { label: 'partially_correct', text: 'Partially correct', color: 'var(--status-warning)' },
  { label: 'incorrect', text: 'Incorrect', color: 'var(--status-critical)' },
  { label: 'no_answer', text: 'No answer', color: 'var(--status-serious)' },
  { label: 'disputed', text: 'Disputed', color: 'var(--label-disputed)' },
  { label: 'error', text: 'Error', color: 'var(--text-primary)' },
  { label: 'missing', text: 'Missing (not resolved)', color: 'var(--label-neutral)' },
]
const ROW_HEIGHT = 36
const AXIS_HEIGHT = 30
const BAR_SIZE = 20
const SURFACE_GAP = 2
const LABEL_WIDTH = 190

interface BreakdownChartProps {
  arms: QualityArm[]
}

interface TooltipProps {
  active?: boolean
  payload?: readonly { payload: Record<string, number | string> }[]
}

function BreakdownTooltip({ active, payload }: TooltipProps) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload
  return (
    <div className="tooltip">
      <div className="name">{row.name}</div>
      {LABEL_STYLES.filter((style) => Number(row[style.label]) > 0).map((style) => (
        <div className="tooltip-row" key={style.label}>
          <span className="tooltip-key" style={{ borderColor: style.color }} />
          <strong>{pct(Number(row[style.label]))}</strong>
          <span className="name">{style.text}</span>
        </div>
      ))}
    </div>
  )
}

/** One 100% stacked bar per arm: the share of every final label. */
export function BreakdownChart({ arms }: BreakdownChartProps) {
  const rows = arms.map((item) => ({
    name: armName(item.arm),
    ...Object.fromEntries(LABEL_STYLES.map((style) => [style.label, item[`${style.label}_share` as keyof QualityArm]])),
  }))
  return (
    <>
      <Legend items={LABEL_STYLES.map((s) => ({ key: s.label, label: s.text, color: s.color }))} />
      <ResponsiveContainer width="100%" height={rows.length * ROW_HEIGHT + AXIS_HEIGHT}>
        <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 16, bottom: 0, left: 0 }}>
          <XAxis
            type="number"
            domain={[0, 1]}
            tickFormatter={(value: number) => pct(value)}
            stroke="var(--axis)"
            tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={LABEL_WIDTH}
            tickLine={false}
            stroke="var(--axis)"
            tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
          />
          <Tooltip
            cursor={{ fill: 'var(--grid)', opacity: 0.5 }}
            content={(props) => (
              <BreakdownTooltip active={props.active} payload={props.payload as TooltipProps['payload']} />
            )}
          />
          {LABEL_STYLES.map((style) => (
            <Bar
              key={style.label}
              isAnimationActive={false}
              dataKey={style.label}
              stackId="labels"
              fill={style.color}
              barSize={BAR_SIZE}
              stroke="var(--surface)"
              strokeWidth={SURFACE_GAP}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </>
  )
}
