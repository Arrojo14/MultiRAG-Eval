import { Panel } from './charts/Panel'
import { pct, usd } from './format'
import type { RunSummary } from './types'

const PROVIDER_NAMES: Record<string, string> = { subq: 'SubQ', google: 'Google' }

function providerName(provider: string): string {
  return PROVIDER_NAMES[provider] ?? provider
}

/** Recorded spend per provider against the owner's budgets; the code never enforces them. */
export function SpendPanel({ spend }: { spend: RunSummary['spend'] }) {
  return (
    <Panel
      title="Spend against budget"
      subtitle="Total cost_usd of every call, per provider; budgets are reference lines, not limits"
      note="Mining is embed_sample, mine_probe and mine_embed. Corpus-level preparation excludes mining and is shared by all runs; re-warms are 4M context window cache warm-ups after the first."
    >
      {spend.providers.map((row) => {
        const share = Math.min(row.total_usd / row.budget_usd, 1)
        const runs = spend.runs.filter((item) => item.provider === row.provider)
        return (
          <div className="spend-row" key={row.provider}>
            <div className="spend-head">
              <strong>{providerName(row.provider)}</strong>
              <span>
                {usd(row.total_usd)} of {usd(row.budget_usd)} ({pct(row.total_usd / row.budget_usd)})
              </span>
            </div>
            <div className="meter" role="img" aria-label={`${providerName(row.provider)} spend against its budget`}>
              <div className="meter-fill" style={{ width: `${share * 100}%` }} />
            </div>
            <dl className="spend-lines">
              <SpendLine label="Mining" usdValue={row.mining_usd} budget={row.budget_usd} />
              <SpendLine label="Corpus-level preparation" usdValue={row.corpus_preparation_usd} budget={row.budget_usd} />
              {runs.map((item) => (
                <SpendLine key={item.run} label={`Run ${item.run}`} usdValue={item.run_usd} budget={row.budget_usd} />
              ))}
              <SpendLine label="Cache re-warms" usdValue={row.rewarms_usd} budget={row.budget_usd} />
            </dl>
          </div>
        )
      })}
    </Panel>
  )
}

/** One spend line: its label, its cost and its share of the provider's budget. */
function SpendLine({ label, usdValue, budget }: { label: string; usdValue: number; budget: number }) {
  return (
    <div className="spend-line">
      <dt>{label}</dt>
      <dd>
        {usd(usdValue)} <span className="muted">({pct(usdValue / budget)})</span>
      </dd>
    </div>
  )
}
