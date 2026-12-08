import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { armColor, armName, sortArms } from '../arms'
import { usd } from '../format'
import type { CostLatency } from '../types'
import { ArmLegend } from './Panel'

const MAX_QUERIES = 1000
const STEP = 50
const LINE_WIDTH = 2
const CROSSING_RADIUS = 5
const SURFACE_RING = 2

interface TooltipProps {
  active?: boolean
  label?: number | string
  payload?: readonly { dataKey: string; value: number }[]
}

function BreakEvenTooltip({ active, label, payload }: TooltipProps) {
  if (!active || !payload?.length) return null
  return (
    <div className="tooltip">
      <div className="name">{label} queries</div>
      {[...payload]
        .sort((a, b) => a.value - b.value)
        .map((item) => (
          <div className="tooltip-row" key={item.dataKey}>
            <span className="tooltip-key" style={{ borderColor: armColor(item.dataKey) }} />
            <strong>{usd(item.value)}</strong>
            <span className="name">{armName(item.dataKey)}</span>
          </div>
        ))}
    </div>
  )
}

interface CostLine {
  preparation: number
  perQuery: number
}

function costAt(line: CostLine, queries: number): number {
  return line.preparation + queries * line.perQuery
}

/** Total cost against number of queries, one line per answering arm, with the crossing points marked. */
export function BreakEvenChart({ cost }: { cost: CostLatency }) {
  const lines: Record<string, CostLine> = Object.fromEntries(
    cost.preparation.map((row) => [
      row.arm,
      {
        preparation: row.preparation_usd,
        perQuery: cost.per_query.find((item) => item.arm === row.arm)?.per_query_usd ?? 0,
      },
    ]),
  )
  const arms = sortArms(Object.keys(lines))
  const points = Array.from({ length: MAX_QUERIES / STEP + 1 }, (_, i) => {
    const queries = i * STEP
    return Object.fromEntries([['queries', queries], ...arms.map((arm) => [arm, costAt(lines[arm], queries)])])
  })
  const crossings = cost.break_even.filter(
    (c): c is typeof c & { queries: number } => c.queries !== null && c.queries >= 0 && c.queries <= MAX_QUERIES,
  )
  return (
    <>
      <ArmLegend arms={arms} />
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={points} margin={{ top: 8, right: 16, bottom: 16, left: 8 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis
            dataKey="queries"
            type="number"
            domain={[0, MAX_QUERIES]}
            ticks={[0, 200, 400, 600, 800, 1000]}
            stroke="var(--axis)"
            tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
            label={{ value: 'Queries', position: 'insideBottom', offset: -8, fill: 'var(--text-secondary)', fontSize: 12 }}
          />
          <YAxis
            tickFormatter={(value: number) => usd(value)}
            stroke="var(--axis)"
            tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
            width={70}
          />
          <Tooltip
            content={(props) => (
              <BreakEvenTooltip
                active={props.active}
                label={props.label}
                payload={props.payload as TooltipProps['payload']}
              />
            )}
          />
          {arms.map((arm) => (
            <Line
              key={arm}
              dataKey={arm}
              stroke={armColor(arm)}
              strokeWidth={LINE_WIDTH}
              dot={false}
              isAnimationActive={false}
            />
          ))}
          {crossings.map((c) => (
            <ReferenceDot
              key={`${c.a}-${c.b}`}
              x={c.queries}
              y={costAt(lines[c.a], c.queries)}
              r={CROSSING_RADIUS}
              fill="var(--text-primary)"
              stroke="var(--surface)"
              strokeWidth={SURFACE_RING}
              ifOverflow="visible"
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </>
  )
}
