import { armColor, armName } from './arms'
import { Panel } from './charts/Panel'
import { pct } from './format'
import { LabelChip } from './LabelChip'
import { questionHref } from './route'
import type { Adjudication, CorrectedAccuracy, CorrectedKey, PairedDifference } from './types'

const KEPT = 'keep_original'
const PERCENT_POINTS = 100

function interval(low: number, high: number): string {
  return `${pct(low)} to ${pct(high)}`
}

function gain(row: CorrectedAccuracy): string {
  const points = (row.corrected_accuracy_share - row.original_accuracy_share) * PERCENT_POINTS
  return `+${points.toFixed(1)} points`
}

function AccuracyTable({ rows }: { rows: CorrectedAccuracy[] }) {
  return (
    <table className="figures">
      <thead>
        <tr>
          <th>Arm</th><th>Corrected key (headline)</th><th>95% CI</th>
          <th>Original key</th><th>95% CI</th><th>Change</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.arm}>
            <td><span className="swatch" style={{ background: armColor(row.arm) }} /> {armName(row.arm)}</td>
            <td>{pct(row.corrected_accuracy_share)}</td>
            <td>{interval(row.corrected_ci_low_share, row.corrected_ci_high_share)}</td>
            <td>{pct(row.original_accuracy_share)}</td>
            <td>{interval(row.original_ci_low_share, row.original_ci_high_share)}</td>
            <td>{gain(row)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function PairsTable({ original, corrected }: { original: PairedDifference[]; corrected: PairedDifference[] }) {
  return (
    <table className="figures">
      <thead>
        <tr><th>A minus B</th><th>Corrected key</th><th>Original key</th></tr>
      </thead>
      <tbody>
        {original.map((row, index) => {
          const other = corrected[index]
          return (
            <tr key={`${row.a}-${row.b}`}>
              <td>{armName(row.a)} minus {armName(row.b)}</td>
              <td>{pct(other.diff_share)} ({interval(other.ci_low_share, other.ci_high_share)})</td>
              <td>{pct(row.diff_share)} ({interval(row.ci_low_share, row.ci_high_share)})</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

function KeyLabels({ row, arm }: { row: Adjudication; arm: string }) {
  const original = row[`${arm}_original`] ?? null
  const corrected = row[`${arm}_corrected`] ?? null
  return (
    <td>
      <div><LabelChip label={original} /></div>
      {row.decision !== KEPT && <div><LabelChip label={corrected} /></div>}
    </td>
  )
}

function AdjudicationTable({ rows, arms }: { rows: Adjudication[]; arms: string[] }) {
  return (
    <div className="table-scroll">
      <table className="adjudication">
        <thead>
          <tr>
            <th>Question</th><th>Decision</th><th>Original answer</th><th>Corrected answer</th><th>Evidence</th>
            <th>Reason</th>
            {arms.map((arm) => <th key={arm}>{armName(arm)}: original, then corrected</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.question_id}>
              <td><a className="question-link" href={questionHref(row.question_id)}>{row.question_id}</a></td>
              <td>{row.decision === KEPT ? 'kept' : 'corrected'}</td>
              <td>{row.original_answer}</td>
              <td>{row.corrected_answer ?? '-'}</td>
              <td>{row.evidence}</td>
              <td>{row.reason}</td>
              {arms.map((arm) => <KeyLabels key={arm} row={row} arm={arm} />)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** The R22 corrected answer key, the headline one, beside the original: accuracy, paired differences, adjudication. */
export function CorrectedKeyPanel({ data }: { data: CorrectedKey }) {
  const arms = data.accuracy.map((row) => row.arm)
  const adjudicated = data.adjudication.length
  const corrected = data.adjudication.filter((row) => row.decision !== KEPT).length
  return (
    <Panel
      title="Corrected answer key (R22)"
      subtitle={`Strict accuracy of the three current arms with ${corrected} of ${adjudicated} adjudicated gold answers corrected; the corrected key gives the headline accuracy`}
      note={data.caveat}
    >
      <AccuracyTable rows={data.accuracy} />
      <h4>Paired accuracy difference (bootstrap)</h4>
      <PairsTable original={data.pairs_original_key} corrected={data.pairs_corrected_key} />
      <details className="table-view">
        <summary>Adjudication of {adjudicated} questions (blind, per-question labels)</summary>
        <AdjudicationTable rows={data.adjudication} arms={arms} />
      </details>
    </Panel>
  )
}
