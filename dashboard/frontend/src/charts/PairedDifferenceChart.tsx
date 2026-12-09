import { armName } from '../arms'
import { pct } from '../format'
import type { PairedDifference } from '../types'

/* Each pair takes two lines: its name, then its interval on the shared axis. */
const ROW_HEIGHT = 48
const LABEL_OFFSET = 14
const PLOT_OFFSET = 32
const TOP = 4
const AXIS_HEIGHT = 28
const WIDTH = 600
const PLOT_LEFT = 24
const PLOT_RIGHT = 24
const DOT_RADIUS = 5
const SURFACE_RING = 2
const WHISKER = 5
/** The axis runs to the next tenth past the widest interval, at least ±10 points. */
const DOMAIN_STEP = 0.1

function domainOf(pairs: PairedDifference[]): number {
  const widest = Math.max(DOMAIN_STEP, ...pairs.flatMap((pair) => [Math.abs(pair.ci_low_share), Math.abs(pair.ci_high_share)]))
  return Math.ceil(widest / DOMAIN_STEP - 1e-9) * DOMAIN_STEP
}

function scaleFor(domain: number): (value: number) => number {
  const plot = WIDTH - PLOT_LEFT - PLOT_RIGHT
  return (value) => PLOT_LEFT + ((value + domain) / (2 * domain)) * plot
}

function describe(pair: PairedDifference): string {
  return `${armName(pair.a)} minus ${armName(pair.b)}: ${pct(pair.diff_share)}, 95% interval ${pct(pair.ci_low_share)} to ${pct(pair.ci_high_share)}`
}

/** Paired accuracy differences as dots with 95% intervals around a zero line. */
export function PairedDifferenceChart({ pairs }: { pairs: PairedDifference[] }) {
  const height = TOP + pairs.length * ROW_HEIGHT + AXIS_HEIGHT
  const axisY = TOP + pairs.length * ROW_HEIGHT
  const domain = domainOf(pairs)
  const scale = scaleFor(domain)
  const ticks = [-domain, -domain / 2, 0, domain / 2, domain]
  return (
    <svg viewBox={`0 0 ${WIDTH} ${height}`} width="100%" role="img" aria-label="Paired accuracy differences">
      {ticks.map((tick) => (
        <g key={tick}>
          <line
            x1={scale(tick)}
            x2={scale(tick)}
            y1={TOP}
            y2={axisY}
            stroke={tick === 0 ? 'var(--axis)' : 'var(--grid)'}
            strokeDasharray={tick === 0 ? '4 3' : undefined}
          />
          <text x={scale(tick)} y={axisY + 18} textAnchor="middle" fontSize={12} fill="var(--text-secondary)" className="num">
            {pct(tick)}
          </text>
        </g>
      ))}
      {pairs.map((pair, index) => {
        const top = TOP + index * ROW_HEIGHT
        const y = top + PLOT_OFFSET
        return (
          <g key={`${pair.a}-${pair.b}`}>
            <title>{describe(pair)}</title>
            <rect x={0} y={top} width={WIDTH} height={ROW_HEIGHT} fill="transparent" />
            <text x={0} y={top + LABEL_OFFSET} fontSize={13} fill="var(--text-primary)">
              {armName(pair.a)} minus {armName(pair.b)}
              <tspan fill="var(--text-secondary)" dx={8}>{pct(pair.diff_share)}</tspan>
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
