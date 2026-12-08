import {
  CartesianGrid,
  ErrorBar,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { armColor, armName, sortArms } from '../arms'
import { pct, usd } from '../format'
import type { HeadlineAccuracy } from '../headline'
import type { PerQueryRow } from '../types'
import { ArmLegend } from './Panel'

interface Point {
  arm: string
  cost: number
  accuracy: number
  error: [number, number]
  original: number | null
}

const HIT_RADIUS = 14
const DOT_RADIUS = 5
const SURFACE_RING = 2

interface DotProps {
  cx?: number
  cy?: number
  payload?: Point
}

function Dot({ cx, cy, payload }: DotProps) {
  if (cx === undefined || cy === undefined || !payload) return null
  return (
    <g>
      <circle cx={cx} cy={cy} r={HIT_RADIUS} fill="transparent" />
      <circle
        cx={cx}
        cy={cy}
        r={DOT_RADIUS}
        fill={armColor(payload.arm)}
        stroke="var(--surface)"
        strokeWidth={SURFACE_RING}
      />
    </g>
  )
}

interface TooltipProps {
  active?: boolean
  payload?: readonly { payload: Point }[]
}

function PointTooltip({ active, payload }: TooltipProps) {
  if (!active || !payload?.length) return null
  const point = payload[0].payload
  return (
    <div className="tooltip">
      <div className="name">{armName(point.arm)}</div>
      <strong>{pct(point.accuracy)}</strong>
      <div className="name">
        95% CI {pct(point.accuracy - point.error[0])} to {pct(point.accuracy + point.error[1])}
      </div>
      {point.original !== null && <div className="name">original key {pct(point.original)}</div>}
      <div className="name">{usd(point.cost)} per query</div>
    </div>
  )
}

/** Strict accuracy with its interval against cost per query on a log axis. */
export function QualityCostScatter({ headline, perQuery }: { headline: HeadlineAccuracy[]; perQuery: PerQueryRow[] }) {
  const points: Point[] = sortArms(headline.map((item) => item.arm)).flatMap((arm) => {
    const row = headline.find((item) => item.arm === arm)
    const cost = perQuery.find((item) => item.arm === arm)?.per_query_usd ?? 0
    if (!row || cost <= 0) return []
    return [
      {
        arm,
        cost,
        accuracy: row.accuracy,
        error: [row.accuracy - row.ciLow, row.ciHigh - row.accuracy],
        original: row.original,
      } satisfies Point,
    ]
  })
  return (
    <>
      <ArmLegend arms={points.map((point) => point.arm)} />
      <ResponsiveContainer width="100%" height={320}>
        <ScatterChart margin={{ top: 8, right: 24, bottom: 16, left: 8 }}>
          <CartesianGrid stroke="var(--grid)" />
          <XAxis
            dataKey="cost"
            type="number"
            scale="log"
            domain={['auto', 'auto']}
            tickFormatter={(value: number) => usd(value)}
            stroke="var(--axis)"
            tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
            label={{ value: 'Cost per query (log scale)', position: 'insideBottom', offset: -8, fill: 'var(--text-secondary)', fontSize: 12 }}
          />
          <YAxis
            dataKey="accuracy"
            type="number"
            domain={[0, 1]}
            tickFormatter={(value: number) => pct(value)}
            stroke="var(--axis)"
            tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
            width={56}
          />
          <Tooltip
            cursor={false}
            content={(props) => (
              <PointTooltip active={props.active} payload={props.payload as TooltipProps['payload']} />
            )}
          />
          {points.map((point) => (
            <Scatter key={point.arm} data={[point]} shape={<Dot />} isAnimationActive={false}>
              <ErrorBar dataKey="error" direction="y" width={6} stroke={armColor(point.arm)} strokeWidth={1.5} />
            </Scatter>
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </>
  )
}
