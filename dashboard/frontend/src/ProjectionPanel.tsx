import { Panel } from './charts/Panel'
import { usd } from './format'
import type { Projection } from './types'

const PROVIDER_NAMES: Record<string, string> = { subq: 'SubQ', google: 'Google' }
const MINUTES_PER_HOUR = 60

function minutes(value: number): string {
  return value >= MINUTES_PER_HOUR ? `${(value / MINUTES_PER_HOUR).toFixed(1)} h` : `${value.toFixed(1)} min`
}

/** The full-run projection from the pilot: formulas, totals against budget, worst case, wall time. */
export function ProjectionPanel({ projection }: { projection: Projection }) {
  return (
    <>
      <Panel
        title="Full-run projection per provider"
        subtitle="Spend so far plus the projected remaining preparation and queries, against the budgets"
        note="Worst case: 4M context window answers never hit the cache, so every question pays the uncached prompt."
      >
        <table>
          <thead>
            <tr>
              <th>Provider</th>
              <th>Spent</th>
              <th>Projected</th>
              <th>Total</th>
              <th>Budget</th>
              <th>Worst case</th>
            </tr>
          </thead>
          <tbody>
            {projection.totals.map((row) => (
              <tr key={row.provider}>
                <td>{PROVIDER_NAMES[row.provider] ?? row.provider}</td>
                <td>{usd(row.spent_usd)}</td>
                <td>{usd(row.projected_usd)}</td>
                <td>{usd(row.total_usd)}</td>
                <td>{usd(row.budget_usd)}</td>
                <td>{usd(row.worst_case_total_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">
          Inputs: {Object.entries(projection.inputs).map(([key, value]) => `${key.replace(/_/g, ' ')} ${Number.isInteger(value) ? value.toLocaleString('en-US') : value.toPrecision(4)}`).join('; ')}.
        </p>
      </Panel>
      <Panel title="Projected items" subtitle="Each line shows its formula and inputs">
        <div className="table-scroll">
          <table>
            <thead>
              <tr><th>Item</th><th>Provider</th><th>Formula</th><th>Projected</th></tr>
            </thead>
            <tbody>
              {projection.items.map((row) => (
                <tr key={`${row.item}-${row.provider}`}>
                  <td>{row.item}</td>
                  <td>{PROVIDER_NAMES[row.provider] ?? row.provider}</td>
                  <td>{row.formula}</td>
                  <td>{usd(row.projected_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel title="Projected wall time per step" subtitle="From the pilot's call durations">
        <table>
          <thead>
            <tr><th>Step</th><th>Formula</th><th>Time</th></tr>
          </thead>
          <tbody>
            {projection.wall_time.map((row) => (
              <tr key={row.step}>
                <td>{row.step}</td>
                <td>{row.formula}</td>
                <td>{minutes(row.minutes)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </>
  )
}
