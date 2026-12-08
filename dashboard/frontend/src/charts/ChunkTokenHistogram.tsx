import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { tokens } from '../format'
import type { TokenBin } from '../preparationTypes'

interface ChunkTokenHistogramProps {
  bins: TokenBin[]
  minTokens: number
  targetTokens: number
  capTokens: number
}

interface TooltipProps {
  active?: boolean
  payload?: readonly { payload: TokenBin }[]
}

const HEIGHT = 240
const BAR_COLOR = 'var(--label-neutral)'
const END_RADIUS: [number, number, number, number] = [4, 4, 0, 0]
const AXIS_TICK = { fill: 'var(--text-secondary)', fontSize: 12 }

function BinTooltip({ active, payload }: TooltipProps) {
  if (!active || !payload?.length) return null
  const bin = payload[0].payload
  return (
    <div className="tooltip">
      <div className="name">
        {bin.start} to {bin.end - 1} tokens
      </div>
      <strong>{tokens(bin.chunks)} chunks</strong>
    </div>
  )
}

/** Chunks per token-count bin, with the chunker's minimum, target and hard cap marked. */
export function ChunkTokenHistogram({ bins, minTokens, targetTokens, capTokens }: ChunkTokenHistogramProps) {
  const lines = [
    { x: minTokens, label: `min ${minTokens}` },
    { x: targetTokens, label: `target ${targetTokens}` },
    { x: capTokens, label: `cap ${capTokens}` },
  ]
  return (
    <ResponsiveContainer width="100%" height={HEIGHT}>
      <BarChart data={bins} margin={{ top: 18, right: 16, bottom: 4, left: 0 }} barCategoryGap={1}>
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis
          dataKey="start"
          type="number"
          domain={[0, 'dataMax + 50']}
          tick={AXIS_TICK}
          stroke="var(--axis)"
          tickFormatter={(value: number) => String(value)}
        />
        <YAxis tick={AXIS_TICK} stroke="var(--axis)" width={48} />
        <Tooltip cursor={{ fill: 'var(--grid)', opacity: 0.5 }} content={(props) => (
          <BinTooltip active={props.active} payload={props.payload as TooltipProps['payload']} />
        )} />
        <Bar dataKey="chunks" isAnimationActive={false} fill={BAR_COLOR} radius={END_RADIUS} />
        {lines.map((line) => (
          <ReferenceLine
            key={line.label}
            x={line.x}
            stroke="var(--text-secondary)"
            strokeDasharray="4 3"
            label={{ value: line.label, position: 'top', fill: 'var(--text-secondary)', fontSize: 11 }}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}
