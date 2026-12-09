import { StatusChip } from './StatusChip'

export interface PipelineStep {
  title: string
  detail: string
  file: string
  status: 'pass' | 'pending'
  statusText: string
}

interface Layout {
  className: string
  width: number
  boxWidth: number
  boxHeight: number
  gap: number
  vertical: boolean
}

const TITLE = 'Chunking pipeline, from PDF filings to the LanceDB index'
const RADIUS = 8
const ARROW_INSET = 4
/* Wide screens read the steps left to right; narrow ones top to bottom, so no step sits alone on a row. */
const WIDE: Layout = { className: 'pipeline-wide', width: 1248, boxWidth: 156, boxHeight: 272, gap: 26, vertical: false }
const NARROW: Layout = { className: 'pipeline-narrow', width: 360, boxWidth: 360, boxHeight: 150, gap: 30, vertical: true }

function boxOrigin(layout: Layout, index: number): [number, number] {
  const offset = index * ((layout.vertical ? layout.boxHeight : layout.boxWidth) + layout.gap)
  return layout.vertical ? [0, offset] : [offset, 0]
}

function arrowPath(layout: Layout, index: number): string {
  const [x, y] = boxOrigin(layout, index)
  if (layout.vertical) {
    const middle = layout.boxWidth / 2
    return `M ${middle} ${y + layout.boxHeight + ARROW_INSET} V ${y + layout.boxHeight + layout.gap - ARROW_INSET}`
  }
  const middle = layout.boxHeight / 2
  return `M ${x + layout.boxWidth + ARROW_INSET} ${middle} H ${x + layout.boxWidth + layout.gap - ARROW_INSET}`
}

function Diagram({ steps, layout }: { steps: PipelineStep[]; layout: Layout }) {
  const span = steps.length * (layout.vertical ? layout.boxHeight : layout.boxWidth) + (steps.length - 1) * layout.gap
  const height = layout.vertical ? span : layout.boxHeight
  const markerId = `${layout.className}-arrow`
  return (
    <svg className={layout.className} viewBox={`0 0 ${layout.width} ${height}`} width="100%" role="img" aria-label={TITLE}>
      <title>{TITLE}</title>
      <defs>
        <marker id={markerId} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto">
          <path d="M 0 0 L 8 4 L 0 8 z" fill="var(--text-secondary)" />
        </marker>
      </defs>
      {steps.map((step, index) => {
        const [x, y] = boxOrigin(layout, index)
        return (
          <g key={step.title}>
            <rect
              x={x + 0.5}
              y={y + 0.5}
              width={layout.boxWidth - 1}
              height={layout.boxHeight - 1}
              rx={RADIUS}
              fill="var(--surface)"
              stroke="var(--border)"
            />
            <foreignObject x={x} y={y} width={layout.boxWidth} height={layout.boxHeight}>
              <div className="pipeline-step">
                <strong>{step.title}</strong>
                <span>{step.detail}</span>
                <code>{step.file}</code>
                <StatusChip status={step.status} text={step.statusText} />
              </div>
            </foreignObject>
            {index < steps.length - 1 && (
              <path d={arrowPath(layout, index)} stroke="var(--text-secondary)" strokeWidth={1.5} markerEnd={`url(#${markerId})`} />
            )}
          </g>
        )
      })}
    </svg>
  )
}

/** The chunking pipeline as one diagram: boxes joined by arrows, across on wide screens and down on narrow ones. */
export function PipelineDiagram({ steps }: { steps: PipelineStep[] }) {
  return (
    <div className="pipeline">
      <Diagram steps={steps} layout={WIDE} />
      <Diagram steps={steps} layout={NARROW} />
    </div>
  )
}
