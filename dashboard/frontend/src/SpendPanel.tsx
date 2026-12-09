import { armColor, armName } from './arms'
import { Panel } from './charts/Panel'
import { pct, usd } from './format'
import type { RunSummary } from './types'

const METHOD_NAMES: Record<string, string> = {
  corpus_preparation: 'Shared corpus preparation',
  earlier_experiments: 'Earlier experiments',
}

function methodName(method: string): string {
  return METHOD_NAMES[method] ?? armName(method)
}

/** Everything recorded so far, every run and the corpus-level calls, split by method. */
export function SpendPanel({ spend }: { spend: RunSummary['spend'] }) {
  return (
    <Panel
      title="Spend by method"
      subtitle="Total cost_usd of every call in the database, whichever run is selected"
      note="Shared corpus preparation is the corpus-level embedding the hybrid methods share. Earlier experiments are the removed JEV arms (R21)."
    >
      <p className="spend-total">{usd(spend.total_usd)}</p>
      {spend.methods.map((row) => {
        const share = spend.total_usd > 0 ? row.usd / spend.total_usd : 0
        return (
          <div className="spend-row" key={row.method}>
            <div className="spend-head">
              <strong>{methodName(row.method)}</strong>
              <span>
                {usd(row.usd)} <span className="muted">({pct(share)})</span>
              </span>
            </div>
            <div className="meter" role="img" aria-label={`${methodName(row.method)}: ${pct(share)} of the total spend`}>
              <div className="meter-fill" style={{ width: `${share * 100}%`, background: armColor(row.method) }} />
            </div>
          </div>
        )
      })}
    </Panel>
  )
}
