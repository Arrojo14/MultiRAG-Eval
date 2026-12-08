import { Bar, BarChart, Cell, ErrorBar, LabelList, Rectangle, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { BarShapeProps } from 'recharts'
import { armColor, armName } from '../arms'
import { pct } from '../format'

export interface ArmDatum {
  arm: string
  value: number
  /** Second stacked segment, part of the total, drawn in a lighter tone of the arm colour. */
  extra?: number
  /** Whisker lengths below and above `value`. */
  error?: [number, number]
  /** A second value of the same measure, drawn as a tick across the bar (unstacked bars only). */
  reference?: number
}

interface ArmBarChartProps {
  data: ArmDatum[]
  format: (value: number) => string
  tickFormat?: (value: number) => string
  domain?: [number, number]
  extraLabel?: string
  /** What `reference` is, for the tooltip, such as "original key". */
  referenceLabel?: string
  /** Arms whose axis label carries `mark`, pointing to a footnote. */
  marked?: ReadonlySet<string>
  mark?: string
}

const ROW_HEIGHT = 36
const AXIS_HEIGHT = 30
const BAR_SIZE = 20
const LABEL_WIDTH = 190
const SURFACE_GAP = 2
const END_RADIUS: [number, number, number, number] = [0, 4, 4, 0]
const EXTRA_OPACITY = 0.45
const LABEL_ROOM = 0.25
const TICK_OVERHANG = 4
const TICK_WIDTH = 2

interface TooltipProps {
  active?: boolean
  payload?: readonly { payload: ArmDatum & { name: string } }[]
  format: (value: number) => string
  extraLabel?: string
  referenceLabel?: string
}

function ArmTooltip({ active, payload, format, extraLabel, referenceLabel }: TooltipProps) {
  if (!active || !payload?.length) return null
  const datum = payload[0].payload
  return (
    <div className="tooltip">
      <div className="tooltip-row">
        <span className="tooltip-key" style={{ borderColor: armColor(datum.arm) }} />
        <span className="name">{datum.name}</span>
      </div>
      <strong>{format(datum.value + (datum.extra ?? 0))}</strong>
      {datum.extra ? (
        <div className="name">
          of which {format(datum.extra)} {extraLabel}
        </div>
      ) : null}
      {datum.error && (
        <div className="name">
          95% CI {pct(datum.value - datum.error[0])} to {pct(datum.value + datum.error[1])}
        </div>
      )}
      {datum.reference != null && (
        <div className="name">
          {referenceLabel} {format(datum.reference)}
        </div>
      )}
    </div>
  )
}

/** A bar with a tick across it at its datum's `reference`; the value axis starts at 0. */
function BarWithReference(props: BarShapeProps) {
  const { x, y, width, height, payload } = props
  const reference = (payload as ArmDatum).reference
  const value = (payload as ArmDatum).value
  const tickX = reference != null && value > 0 ? x + (width * reference) / value : null
  return (
    <g>
      <Rectangle {...props} />
      {tickX !== null && (
        <line
          x1={tickX}
          x2={tickX}
          y1={y - TICK_OVERHANG}
          y2={y + height + TICK_OVERHANG}
          stroke="var(--text-primary)"
          strokeWidth={TICK_WIDTH}
        />
      )}
    </g>
  )
}

/** Horizontal bars, one per arm, each in its arm colour. */
export function ArmBarChart({ data, format, tickFormat, domain, extraLabel, referenceLabel, marked, mark }: ArmBarChartProps) {
  const rows = data.map((datum) => ({
    ...datum,
    name: marked?.has(datum.arm) ? `${armName(datum.arm)} ${mark}` : armName(datum.arm),
    extra: datum.extra ?? 0,
    total: datum.value + (datum.extra ?? 0),
    room: Math.max(...data.map((item) => item.value + (item.extra ?? 0))) * LABEL_ROOM,
  }))
  const stacked = rows.some((row) => row.extra > 0)
  const hasError = rows.some((row) => row.error)
  const hasReference = !stacked && rows.some((row) => row.reference != null)
  const xDomain: [number | string, number | string] = domain ?? [0, 'auto']
  return (
    <ResponsiveContainer width="100%" height={rows.length * ROW_HEIGHT + AXIS_HEIGHT}>
      <BarChart
        data={rows}
        layout="vertical"
        margin={{ top: 0, right: 56, bottom: 0, left: 0 }}
        barCategoryGap={8}
      >
        <XAxis
          type="number"
          domain={xDomain}
          tickFormatter={tickFormat ?? format}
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
            <ArmTooltip
              active={props.active}
              payload={props.payload as TooltipProps['payload']}
              format={format}
              extraLabel={extraLabel}
              referenceLabel={referenceLabel}
            />
          )}
        />
        <Bar
          dataKey="value"
          isAnimationActive={false}
          stackId="arm"
          barSize={BAR_SIZE}
          radius={stacked ? 0 : END_RADIUS}
          stroke="var(--surface)"
          strokeWidth={SURFACE_GAP}
          shape={hasReference ? BarWithReference : undefined}
        >
          {rows.map((row) => (
            <Cell key={row.arm} fill={armColor(row.arm)} />
          ))}
          {hasError && (
            <ErrorBar dataKey="error" direction="x" width={6} stroke="var(--text-primary)" strokeWidth={1.5} />
          )}
          {!stacked && !hasError && (
            <LabelList
              dataKey="value"
              position="right"
              formatter={(value) => format(Number(value))}
              fill="var(--text-primary)"
              fontSize={12}
            />
          )}
        </Bar>
        {stacked && (
          <Bar
            dataKey="extra"
            isAnimationActive={false}
            stackId="arm"
            barSize={BAR_SIZE}
            radius={END_RADIUS}
            stroke="var(--surface)"
            strokeWidth={SURFACE_GAP}
          >
            {rows.map((row) => (
              <Cell key={row.arm} fill={armColor(row.arm)} fillOpacity={EXTRA_OPACITY} />
            ))}
          </Bar>
        )}
        {stacked && (
          <Bar dataKey="room" stackId="arm" barSize={BAR_SIZE} isAnimationActive={false} fill="transparent">
            <LabelList
              dataKey="total"
              position="insideLeft"
              formatter={(value) => format(Number(value))}
              fill="var(--text-primary)"
              fontSize={12}
            />
          </Bar>
        )}
      </BarChart>
    </ResponsiveContainer>
  )
}
