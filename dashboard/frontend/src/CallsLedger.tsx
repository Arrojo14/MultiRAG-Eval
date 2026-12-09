import { armName } from './arms'
import { Panel } from './charts/Panel'
import { ms, tokens, usd } from './format'
import type { CallsGroup } from './types'

const CORPUS_SCOPE = 'corpus'
const LOCAL_PROVIDER = 'local'

/** Every row of the calls table grouped by scope, phase, arm and stage, local stages included. */
export function CallsLedger({ groups }: { groups: CallsGroup[] | null }) {
  return (
    <Panel
      title="Calls ledger"
      subtitle="Corpus-level preparation (no run) and this run's calls; local stages are recorded at cost 0"
    >
      {groups === null ? (
        <p className="muted">Loading</p>
      ) : groups.length === 0 ? (
        <p className="muted">No call has been recorded yet.</p>
      ) : (
        <div className="table-scroll">
          <table className="ledger">
            <thead>
              <tr>
                <th>Scope</th><th>Phase</th><th>Arm</th><th>Stage</th><th>Provider / model</th><th>Calls</th>
                <th>Blocked</th><th>Errors</th><th>Items</th><th>Input</th><th>Cached</th><th>Output</th><th>o200k</th>
                <th>Cost</th><th>Median</th><th>Total time</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((row) => (
                <tr
                  key={`${row.scope}-${row.phase}-${row.arm}-${row.stage}-${row.model}`}
                  className={row.provider === LOCAL_PROVIDER ? 'inherited' : undefined}
                >
                  <td>{row.scope === CORPUS_SCOPE ? 'corpus (no run)' : row.scope}</td>
                  <td>{row.phase}</td>
                  <td>{armName(row.arm)}</td>
                  <td>{row.stage}</td>
                  <td>{row.provider} / {row.model}</td>
                  <td>{row.calls}</td>
                  <td>{row.blocked}</td>
                  <td>{row.errors}</td>
                  <td>{tokens(row.items)}</td>
                  <td>{tokens(row.tokens_in)}</td>
                  <td>{tokens(row.tokens_cached)}</td>
                  <td>{tokens(row.tokens_out)}</td>
                  <td>{tokens(row.o200k_tokens)}</td>
                  <td>{usd(row.cost_usd)}</td>
                  <td>{ms(row.median_ms)}</td>
                  <td>{ms(row.total_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}
