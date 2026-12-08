import { useEffect, useState } from 'react'
import { runUrl, useFetch } from './api'
import type { FetchState } from './api'
import { ComparisonView } from './ComparisonView'
import { QuestionList } from './QuestionList'
import { PreparationView } from './preparation/PreparationView'
import { QuestionPage } from './QuestionPage'
import { PREPARATION_HASH, useRoute } from './route'
import type { CallsGroup, CorrectedKey, QuestionRow, RunRow, RunSummary } from './types'

/** Pick the first run: the API lists the headline view first when it exists, then the newest run. */
function defaultRun(runs: RunRow[]): string | null {
  return runs[0]?.run_id ?? null
}

/** Name a run in the picker: the headline view by its caption, a real run with its fusion weight. */
function runLabel(run: RunRow): string {
  if (run.caption !== null) return `${run.run_id}: ${run.caption}`
  return `${run.run_id} · ${run.semantic_weight} semantic (${run.questions} questions, ${run.answers} answers)`
}

/** Keep the corrected-key data only while it belongs to the summary on screen (data stays while loading). */
function correctedKeyOf(data: CorrectedKey | null, runId: string): CorrectedKey | null {
  return data?.run_id === runId ? data : null
}

/** Tell whether the run's corrected key is known, so the headline accuracy never flips once shown. */
function isCorrectedKeySettled(state: FetchState<CorrectedKey | null>, runId: string): boolean {
  return !state.loading || state.data?.run_id === runId
}

export default function App() {
  const route = useRoute()
  const runs = useFetch<RunRow[]>('/api/runs')
  const [chosenRun, setChosenRun] = useState<string | null>(null)
  const runId = chosenRun ?? defaultRun(runs.data ?? [])
  const caption = runs.data?.find((run) => run.run_id === runId)?.caption ?? null
  const summary = useFetch<RunSummary>(route.view === 'comparison' ? runUrl('/api/summary', runId) : null)
  const calls = useFetch<CallsGroup[]>(route.view === 'comparison' ? runUrl('/api/calls', runId) : null)
  const correctedKey = useFetch<CorrectedKey | null>(
    route.view === 'comparison' ? runUrl('/api/corrected-key', runId) : null,
  )
  const questions = useFetch<QuestionRow[]>(route.view === 'comparison' ? runUrl('/api/questions', runId) : null)
  useEffect(() => {
    document.title = 'MultiRAG-Eval dashboard'
  }, [])
  return (
    <div className="app">
      <header className="topbar">
        <h1>MultiRAG-Eval</h1>
        <nav>
          <a href="#/" aria-current={route.view === 'comparison' ? 'page' : undefined}>Comparison</a>
          <a href={PREPARATION_HASH} aria-current={route.view === 'preparation' ? 'page' : undefined}>
            Document preparation
          </a>
        </nav>
      </header>
      {route.view === 'preparation' ? (
        <PreparationView />
      ) : (
        <div className="filters">
          <label>
            Run{' '}
            <select value={runId ?? ''} onChange={(event) => setChosenRun(event.target.value)}>
              {(runs.data ?? []).map((run) => (
                <option key={run.run_id} value={run.run_id}>
                  {runLabel(run)}
                </option>
              ))}
            </select>
          </label>
          {runs.error && <span className="error">Could not load runs: {runs.error}</span>}
        </div>
      )}
      {route.view !== 'preparation' && runs.data?.length === 0 && (
        <div className="empty-state">
          <strong>No runs in data/benchmark.sqlite yet.</strong>
          <p>
            A run appears after its first <code>uv run multirag-eval run --run pilot --filings A,B,C --limit 5 --arm hybrid_vertex</code> (paid). The
            Document preparation view works without one.
          </p>
        </div>
      )}
      {runId !== null && route.view === 'question' && (
        <QuestionPage runId={runId} questionId={route.questionId} />
      )}
      {route.view === 'comparison' && (
        <div className={summary.loading ? 'refetching' : undefined}>
          {summary.error && <p className="error">Could not load the summary: {summary.error}</p>}
          {summary.data && isCorrectedKeySettled(correctedKey, summary.data.run_id) && <ComparisonView summary={summary.data} caption={caption} calls={calls.data} correctedKey={correctedKeyOf(correctedKey.data, summary.data.run_id)} />}
          {questions.data && <h2 className="section-title">Questions</h2>}
          {questions.data && <QuestionList rows={questions.data} />}
        </div>
      )}
    </div>
  )
}
