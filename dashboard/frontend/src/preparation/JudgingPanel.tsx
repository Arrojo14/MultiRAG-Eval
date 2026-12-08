import { useFetch } from '../api'
import { LabelChip } from '../LabelChip'
import type { JudgingView } from '../preparationTypes'

const NONE = '-'

/** The judge flow, labels and resolution rule from evaluation/, and the judge brief shipped with it. */
export function JudgingPanel() {
  const { data, error } = useFetch<JudgingView>('/api/preparation/judging')
  if (error) return <p className="error">Could not load the judging rules: {error}</p>
  if (!data) return null
  const primary = data.rounds.primary?.join(' and ') ?? NONE
  const tiebreak = data.rounds.tiebreak?.join(', ') ?? NONE
  return (
    <>
      <p className="muted small">
        No model is called by the code for judging: blind Claude sub-agents label exported files, and evaluation/judging.py
        stores and resolves their verdicts. Every answering arm is judged against the golden answer; <code>jev_bm25</code> (removed, R21) has no answers. So far: {data.runs} runs, {data.answers} answers, {data.final_verdicts} final verdicts.
      </p>
      <ol className="flow">
        <li className="flow-step">
          <strong>judge export --round primary</strong>
          <span>Every answer of a run, all arms shuffled together (seed {data.shuffle_seed}), arm hidden behind an opaque item id, in batches of {data.batch_size}: question, golden answer, candidate answer.</span>
        </li>
        <li className="flow-step">
          <strong>Primary round</strong>
          <span>Two judges per batch, {primary}, each writes one label and a reason of at most {data.max_reason_words} words per item.</span>
        </li>
        <li className="flow-step">
          <strong>judge ingest</strong>
          <span>Strict, per file: it exists, every line parses, the item ids are exactly the batch's, each once, every label is allowed, every reason has at most {data.max_reason_words} words. A failing file is rejected whole and listed.</span>
        </li>
        <li className="flow-step">
          <strong>Tie-break round</strong>
          <span>Only answers without error where the two primary labels differ, or one is missing, go to {tiebreak}, in new shuffled batches with new ids, without seeing the first labels.</span>
        </li>
        <li className="flow-step">
          <strong>judge resolve</strong>
          <span>resolve_label picks one final label per answer: error, agreed, majority or disputed (disputed counts as not correct).</span>
        </li>
      </ol>
      <p className="small">
        Judge labels: {data.verdict_labels.map((label) => <LabelChip key={label} label={label} />)}. Final labels add{' '}
        {data.final_labels.filter((label) => !data.verdict_labels.includes(label)).map((label) => <LabelChip key={label} label={label} />)}.
        Strict accuracy counts only correct.
      </p>
      <h4>resolve_label on one case per method (computed by the real function)</h4>
      <table>
        <thead>
          <tr><th>Answer error</th><th>Opus</th><th>Sonnet</th><th>Haiku</th><th>Final label</th><th>Method</th></tr>
        </thead>
        <tbody>
          {data.resolution_cases.map((item) => (
            <tr key={item.method}>
              <td>{item.error ?? NONE}</td>
              <td>{item.opus ?? NONE}</td>
              <td>{item.sonnet ?? NONE}</td>
              <td>{item.haiku ?? NONE}</td>
              <td><LabelChip label={item.label} /></td>
              <td>{item.method}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <details className="table-view">
        <summary>
          The judge brief, verbatim from evaluation/judge_brief.txt (<code>judge export</code> writes it beside each batch,
          once per judge, with the batch and verdict paths filled in)
        </summary>
        <pre className="excerpt">{data.rubric}</pre>
      </details>
    </>
  )
}
