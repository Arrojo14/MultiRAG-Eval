import { armName } from '../arms'
import { pct } from '../format'
import type { PairedDifference } from '../types'

const ROW_HEIGHT = 28
const TOP = 8
const AXIS_HEIGHT = 28
const WIDTH = 860
const LABEL_WIDTH = 400
const PLOT_RIGHT = 24
const DOT_RADIUS = 5
const HIT_HEIGHT = ROW_HEIGHT - 4
const SURFACE_RING = 2
const WHISKER = 5
const TICKS = [-1, -0.5, 0, 0.5, 1]

function scale(value: number): number {
  const plot = WIDTH - LABEL_WIDTH - PLOT_RIGHT
  return LABEL_WIDTH + ((value + 1) / 2) * plot
}

function describe(pair: PairedDifference): string {
  return `${armName(pair.a)} minus ${armName(pair.b)}: ${pct(pair.diff_share)}, 95% interval ${pct(pair.ci_low_share)} to ${pct(pair.ci_high_share)}`
}

/** Paired accuracy differences as dots with 95% intervals around a zero line. */
export function PairedDifferenceChart({ pairs }: { pairs: PairedDifference[] }) {
  const height = TOP + pairs.length * ROW_HEIGHT + AXIS_HEIGHT
  const axisY = TOP + pairs.length * ROW_HEIGHT
  return (
    <svg viewBox={`0 0 ${WIDTH} ${height}`} width="100%" role="img" aria-label="Paired accuracy differences">
      {TICKS.map((tick) => (
        <g key={tick}>
          <line
            x1={scale(tick)}
            x2={scale(tick)}
            y1={TOP}
            y2={axisY}
            stroke={tick === 0 ? 'var(--text-secondary)' : 'var(--grid)'}
            strokeDasharray={tick === 0 ? '4 3' : undefined}
          />
          <text x={scale(tick)} y={axisY + 18} textAnchor="middle" fontSize={12} fill="var(--text-secondary)">
            {pct(tick)}
          </text>
        </g>
      ))}
      {pairs.map((pair, index) => {
        const y = TOP + index * ROW_HEIGHT + ROW_HEIGHT / 2
        return (
          <g key={`${pair.a}-${pair.b}`}>
            <title>{describe(pair)}</title>
            <rect x={0} y={y - HIT_HEIGHT / 2} width={WIDTH} height={HIT_HEIGHT} fill="transparent" />
            <text x={LABEL_WIDTH - 12} y={y + 4} textAnchor="end" fontSize={12} fill="var(--text-secondary)">
              {armName(pair.a)} minus {armName(pair.b)}
            </text>
            <line x1={scale(pair.ci_low_share)} x2={scale(pair.ci_high_share)} y1={y} y2={y} stroke="var(--text-secondary)" strokeWidth={2} />
            {[pair.ci_low_share, pair.ci_high_share].map((end) => (
              <line key={end} x1={scale(end)} x2={scale(end)} y1={y - WHISKER} y2={y + WHISKER} stroke="var(--text-secondary)" strokeWidth={2} />
            ))}
            <circle cx={scale(pair.diff_share)} cy={y} r={DOT_RADIUS} fill="var(--text-primary)" stroke="var(--surface)" strokeWidth={SURFACE_RING} />
          </g>
        )
      })}
    </svg>
  )
}
