import { useState } from 'react'
import { useFetch } from '../api'
import { armName } from '../arms'
import { Panel } from '../charts/Panel'
import { pct } from '../format'
import { LabelChip } from '../LabelChip'
import type { Evidence, PageRef, QuestionExample, QuestionSummary, StoredAnswer } from '../preparationTypes'
import { JudgingPanel } from './JudgingPanel'

interface EvidenceBlockProps {
  docName: string
  evidence: Evidence
  onOpenPage: (page: PageRef) => void
}

function EvidenceBlock({ docName, evidence, onOpenPage }: EvidenceBlockProps) {
  const best = Math.max(...evidence.chunks.map((chunk) => chunk.word_share))
  return (
    <div className="evidence">
      <h4>
        Evidence on page index {evidence.page_index} (PDF page {evidence.page_index + 1}){' '}
        <button type="button" className="link-button" onClick={() => onOpenPage({ doc_name: docName, page_index: evidence.page_index })}>
          show this page and its chunk boundaries above
        </button>
      </h4>
      <pre className="excerpt evidence-text">{evidence.evidence_text}</pre>
      <p className="muted small">
        {evidence.chunks.length} chunk{evidence.chunks.length === 1 ? '' : 's'} cover this page, so each one counts as a gold hit
        if retrieved. Share of the evidence's distinct words found in each chunk (a dashboard aid, not used by the benchmark):
      </p>
      {evidence.chunks.map((chunk) => (
        <details key={chunk.chunk_id} className={chunk.word_share === best ? 'chunk gold' : 'chunk'}>
          <summary>
            <code>{chunk.chunk_id}</code> pages {chunk.page_start}
            {chunk.page_end === chunk.page_start ? '' : ` to ${chunk.page_end}`}, {chunk.tokens} tokens, {pct(chunk.word_share)} of
            evidence words {chunk.word_share === best && <span className="gold-badge">best word match</span>}
          </summary>
          <div className="body">
            <p className="muted">{chunk.header}</p>
            <pre>{chunk.body}</pre>
          </div>
        </details>
      ))}
    </div>
  )
}

function AnswerList({ answers }: { answers: StoredAnswer[] }) {
  if (answers.length === 0) {
    return (
      <div className="empty-state">
        <strong>No model answers yet.</strong>
        <p>
          benchmark.sqlite has no answers for this question: no run has answered it yet. After a run
          (<code>uv run multirag-eval run --run pilot --arm …</code>, paid), each arm's answer appears here from the answers
          table. After <code>judge ingest</code> and <code>judge resolve</code>, every judge's label and reason and the final
          label appear beside it, from the verdicts and final_verdicts tables.
        </p>
      </div>
    )
  }
  return (
    <table>
      <thead>
        <tr><th>Run</th><th>Arm</th><th>Answer</th><th>Final label</th><th>Judges</th></tr>
      </thead>
      <tbody>
        {answers.map((answer) => (
          <tr key={`${answer.run_id}-${answer.arm}`}>
            <td>{answer.run_id}</td>
            <td>{armName(answer.arm)}</td>
            <td>
              <pre>{answer.answer_text || '(empty)'}</pre>
              {answer.error && <span className="error">Error: {answer.error}</span>}
            </td>
            <td>
              <LabelChip label={answer.final_label} />
              {answer.method && <div className="muted small">{answer.method}</div>}
            </td>
            <td>
              {answer.verdicts.length === 0 && <span className="muted">not judged yet</span>}
              {answer.verdicts.map((verdict) => (
                <div key={verdict.judge} className="small">
                  {verdict.judge} ({verdict.round}): <LabelChip label={verdict.label} /> {verdict.reason}
                </div>
              ))}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function QuestionCard({ questionId, onOpenPage }: { questionId: string; onOpenPage: (page: PageRef) => void }) {
  const { data, error } = useFetch<QuestionExample>(`/api/preparation/questions/${encodeURIComponent(questionId)}`)
  if (error) return <p className="error">Could not load the question: {error}</p>
  if (!data) return null
  return (
    <div className="golden">
      <p className="muted small">
        {data.question_id} · {data.company} · {data.doc_name} ({data.form}, {data.period}) · {data.question_type}
        {data.question_reasoning ? ` · ${data.question_reasoning}` : ''}
      </p>
      <h3>{data.question}</h3>
      <h4>Golden answer</h4>
      <p>{data.golden_answer}</p>
      {data.justification && (
        <p className="muted small">FinanceBench justification: {data.justification}</p>
      )}
      {data.evidence.map((evidence, index) => (
        <EvidenceBlock key={index} docName={data.doc_name} evidence={evidence} onOpenPage={onOpenPage} />
      ))}
      <h4>Model answers and how they were judged</h4>
      <AnswerList answers={data.answers} />
    </div>
  )
}

/** Question 6: FinanceBench examples, the chunks holding their evidence, and how answers are judged. */
export function EvidenceSection({ onOpenPage }: { onOpenPage: (page: PageRef) => void }) {
  const questions = useFetch<QuestionSummary[]>('/api/preparation/questions')
  const [chosen, setChosen] = useState<string | null>(null)
  const list = questions.data ?? []
  const questionId = chosen ?? list[0]?.question_id ?? null
  return (
    <section className="prep-section">
      <h2>6. FinanceBench examples and how answers are compared</h2>
      <p className="muted">
        Questions, golden answers and evidence as published in data/raw/financebench/financebench_open_source.jsonl.
        Evidence page numbers there are 0-based PDF page indexes; a retrieved chunk is a gold hit when its page span covers one.
      </p>
      {questions.error && <p className="error">Could not load the questions: {questions.error}</p>}
      <div className="filters">
        <label>
          Question{' '}
          <select value={questionId ?? ''} onChange={(event) => setChosen(event.target.value)}>
            {list.map((question) => (
              <option key={question.question_id} value={question.question_id}>
                {question.run_ids.length > 0 ? `[${question.run_ids.join(', ')}] ` : ''}{question.company}: {question.question.slice(0, 90)}
              </option>
            ))}
          </select>
        </label>
        <span className="muted">{list.filter((question) => question.run_ids.length > 0).length} questions of a run first, then the other {list.filter((question) => question.run_ids.length === 0).length}</span>
      </div>
      {questionId && <QuestionCard questionId={questionId} onOpenPage={onOpenPage} />}
      <Panel title="How an answer is compared with the golden answer">
        <JudgingPanel />
      </Panel>
    </section>
  )
}
