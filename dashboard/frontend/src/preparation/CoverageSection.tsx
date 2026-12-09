import { Panel } from '../charts/Panel'
import { NO_VALUE, tokens } from '../format'
import type { FilingCoverage, IndexStatus, PreparationOverview } from '../preparationTypes'
import { StatusChip } from './StatusChip'

function progress(done: number | null, total: number): string {
  return done === null ? NO_VALUE : `${tokens(done)} / ${tokens(total)}`
}

function pageList(pages: number[]): string {
  return pages.length === 0 ? '0' : `${pages.length} (${pages.slice(0, 4).join(', ')}${pages.length > 4 ? ', …' : ''})`
}

function IndexCard({ index }: { index: IndexStatus }) {
  return (
    <Panel title="Vector store: LanceDB, not Chroma" subtitle={index.store}>
      <p>
        <StatusChip status={index.built ? 'pass' : 'pending'} text={index.built ? 'built' : 'not built yet'} />{' '}
        <code>{index.directory}</code>
      </p>
      {index.table && (
        <table>
          <thead>
            <tr><th>Table</th><th>Rows</th><th>Chunks missing</th><th>Extra rows</th><th>BM25 index</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><code>{index.table.name}</code></td>
              <td>{tokens(index.table.rows)}</td>
              <td>{index.table.missing_chunks}</td>
              <td>{index.table.extra_rows}</td>
              <td>{index.table.has_fts_index ? 'yes' : 'no'}</td>
            </tr>
          </tbody>
        </table>
      )}
      <p className="small">
        <code>{index.database_path}</code>: {tokens(index.embedded_chunks)} of {tokens(index.scope_chunks)} chunks embedded,{' '}
        {tokens(index.jev_encoded_chunks)} JEV-encoded, stored before R21 ({tokens(index.jev_blocked_chunks)} blocked, stored neutral).
      </p>
      {!index.built && <p className="small">What will populate it (the dashboard runs none of these):</p>}
      <ol className="steps">
        {index.steps.map((step) => (
          <li key={step.command}>
            <code>{step.command}</code> <span className="chip">{step.paid ? 'paid API' : 'free, local'}</span>
            <div className="muted small">{step.effect}</div>
          </li>
        ))}
      </ol>
    </Panel>
  )
}

/** Coverage per filing, the last panel of the preparation view. */
export function FilingCoveragePanel({ filings }: { filings: FilingCoverage[] }) {
  return (
    <Panel title="Coverage per filing" subtitle="Manifest order; page indexes are 0-based">
      <FilingTable filings={filings} />
    </Panel>
  )
}

function FilingTable({ filings }: { filings: FilingCoverage[] }) {
  return (
    <div className="table-scroll">
      <table className="coverage-table">
        <thead>
          <tr>
            <th>#</th><th>Filing</th><th>Pages</th><th>Empty</th><th>Page tokens</th><th>Chunks</th><th>Chunk tokens</th>
            <th>Largest</th><th>Multi-page</th><th>Pages outside any chunk</th><th>Pages not fully traced</th>
            <th>Gold pages covered</th><th>Embedded</th><th>JEV-encoded</th><th>In LanceDB</th>
          </tr>
        </thead>
        <tbody>
          {filings.map((row) => (
            <tr key={row.doc_name}>
              <td>{row.order}</td>
              <td>
                {row.doc_name}
              </td>
              <td>{tokens(row.pages)}</td>
              <td>{row.empty_pages}</td>
              <td>{tokens(row.page_tokens)}</td>
              <td>{tokens(row.chunks)}</td>
              <td>{tokens(row.chunk_tokens)}</td>
              <td>{row.max_tokens}</td>
              <td>{row.multi_page_chunks}</td>
              <td>{pageList(row.uncovered_pages)}</td>
              <td>{pageList(row.untraced_pages)}</td>
              <td>{row.gold_pages === 0 ? NO_VALUE : `${row.gold_pages_covered} / ${row.gold_pages}`}</td>
              <td>{progress(row.embedded, row.chunks)}</td>
              <td>{progress(row.jev_encoded, row.chunks)}</td>
              <td>{progress(row.indexed, row.chunks)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Question 4: the checks that exist and the index status; coverage per filing closes the view. */
export function CoverageSection({ overview }: { overview: PreparationOverview }) {
  const counts = { pass: 0, fail: 0, pending: 0 }
  overview.checks.forEach((check) => (counts[check.status] += 1))
  return (
    <section className="prep-section">
      <h2>4. How do we know every document is chunked and indexed correctly?</h2>
      <p className="muted">
        {counts.pass} checks pass, {counts.fail} fail, {counts.pending} wait for a step that has not run. Every check is computed by this
        dashboard from the same files and tables the benchmark uses.
      </p>
      <div className="grid">
        <Panel title="Checks, computed now">
          <table>
            <tbody>
              {overview.checks.map((check) => (
                <tr key={check.name}>
                  <td><StatusChip status={check.status} /></td>
                  <td>
                    {check.name}
                    <div className="muted small">{check.detail}</div>
                    <div className="muted small">{check.source}</div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <IndexCard index={overview.index} />
      </div>
      <details className="table-view">
        <summary>{overview.tests.length} tests guard this pipeline (read from tests/, not run by the dashboard; `uv run pytest` runs them)</summary>
        <table>
          <tbody>
            {overview.tests.map((test) => (
              <tr key={`${test.file}-${test.name}`}>
                <td><code>{test.file}</code></td>
                <td>{test.summary || test.name}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  )
}
