import { useFetch } from '../api'
import { Panel } from '../charts/Panel'
import { tokens } from '../format'
import type { FullContextView } from '../preparationTypes'
import { StatusChip } from './StatusChip'

function FilingOrderBar({ view }: { view: FullContextView }) {
  const total = view.filings.reduce((sum, filing) => sum + filing.block_tokens, 0)
  return (
    <>
      <div className="order-bar" role="img" aria-label="Filing blocks in manifest order, width proportional to tokens">
        {view.filings.map((filing, index) => (
          <span
            key={filing.doc_name}
            className={`order-cell ${index % 2 === 0 ? 'tone-a' : 'tone-b'}${filing.run_ids.length > 0 ? ' pilot' : ''}`}
            style={{ flexGrow: filing.block_tokens / total }}
            title={`${filing.order}. ${filing.doc_name}: ${tokens(filing.block_tokens)} tokens, ${filing.pages} pages, ${filing.question_count} questions${filing.run_ids.length > 0 ? `; in run ${filing.run_ids.join(', ')}` : ''}`}
          />
        ))}
      </div>
      <p className="note">
        {view.filings.length} filing blocks in manifest order (greedy pick order: most golden questions per token first),
        width proportional to tokens. Outlined cells belong to a run's scope. Hover a cell for its name.
      </p>
    </>
  )
}

/** Question 5: how a filing's text is assembled, whole, for the full-context arm. */
export function FullContextSection() {
  const { data, error } = useFetch<FullContextView>('/api/preparation/full-context')
  if (error) return <p className="error">Could not load the full-context view: {error}</p>
  if (!data) return null
  const fits = data.estimated_subq_tokens <= data.window_limit_tokens
  return (
    <section className="prep-section">
      <h2>5. The full-context path (4M context window, SubQ)</h2>
      <p className="muted">
        No chunks and no context file here: each <code>run --arm full_context</code> command renders the run's filings from the
        parsed pages into one context message in memory, so every call of the command sends a byte-identical prefix that
        SubQ can cache. The excerpts below are rendered now, by the same functions.
      </p>
      <div className="grid">
        <Panel title="The three messages of every 4M context window call" subtitle="model_calls.py and corpus/rendering.py">
          <ol className="messages">
            <li><b>system</b>: the answer prompt every arm shares.</li>
            <li>
              <b>user</b>: the context message: <code>{data.preamble_example}</code>, then the filing blocks in manifest order,
              separated by <code>{JSON.stringify(data.filing_separator)}</code> (one blank line).
            </li>
            <li><b>user</b>: <code>{data.question_template}</code>, always last, so the cached prefix never changes.</li>
          </ol>
          <pre className="code-line">{`<filing doc_name="…" company="…" form="…" period="…">
<page number="1">
…page markdown, stripped of leading and trailing blank space…
</page>
<page number="2">
…
</filing>`}</pre>
          <p className="muted small">Page numbers are 1-based (page index + 1). An empty page keeps its tags with nothing between them.</p>
        </Panel>
        <Panel title="Trimming and the window" subtitle="corpus --trim-ratio, and the window guard of the arm">
          <ul className="rules">
            <li>No page or filing is cut short. The only trimming drops whole filings from the end of the manifest when the window estimate is too large.</li>
            <li>
              Manifest final: <b>{data.manifest_final ? 'yes' : 'no'}</b>; measured SubQ/o200k ratio:{' '}
              <b>{data.subq_ratio ?? 'not measured yet'}</b>; filings trimmed: <b>{data.trimmed_doc_names.length ? data.trimmed_doc_names.join(', ') : 'none'}</b>.
            </li>
            <li>
              Estimate for the whole manifest: ceil({data.ratio_used}
              {data.subq_ratio === null ? ', the default ratio' : ''} × (system prompt + preamble + {tokens(data.total_tokens)} filing-block
              tokens + longest question)) = <b>{tokens(data.estimated_subq_tokens)}</b> SubQ tokens, against a limit of{' '}
              {tokens(data.window_limit_tokens)}. <StatusChip status={fits ? 'pass' : 'fail'} text={fits ? 'fits' : 'too large'} />
            </li>
            <li>The {tokens(data.total_tokens)} tokens are within the selection budget of {tokens(data.budget_tokens)}.</li>
          </ul>
        </Panel>
      </div>
      <Panel title="Order of the filings in the context message">
        <FilingOrderBar view={data} />
      </Panel>
      <Panel title="Context message per run" subtitle="Each run renders only its own filings; the window guard checks it before the first call">
        {data.runs.length === 0 ? (
          <p className="muted">No run exists yet: the first <code>run</code> command creates one and fixes its filings.</p>
        ) : (
          <table>
            <thead>
              <tr><th>Run</th><th>Filings</th><th>Filing-block tokens</th><th>Estimated SubQ tokens</th><th>Window</th></tr>
            </thead>
            <tbody>
              {data.runs.map((run) => (
                <tr key={run.run_id}>
                  <td>{run.run_id}</td>
                  <td>{run.filings}</td>
                  <td>{tokens(run.block_tokens)}</td>
                  <td>{tokens(run.estimated_subq_tokens)}</td>
                  <td><StatusChip status={run.fits_window ? 'pass' : 'fail'} text={run.fits_window ? 'fits' : 'too large'} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Panel>
      <div className="grid">
        <Panel title="Real excerpt: start of the context message (first two filings only)">
          <pre className="excerpt">{data.head_excerpt}…</pre>
        </Panel>
        {data.junction_before && (
          <Panel title="Real excerpt: where one filing ends and the next begins">
            <pre className="excerpt">
              …{data.junction_before}
              <span className="separator-mark">{'\n'}↵ blank line (filing separator){'\n'}</span>
              {data.junction_after}…
            </pre>
          </Panel>
        )}
      </div>
    </section>
  )
}
