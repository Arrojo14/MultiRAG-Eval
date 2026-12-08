import { useState } from 'react'
import { armColor, armName, sortArms } from './arms'
import { FINAL_LABELS, LabelChip } from './LabelChip'
import { questionHref } from './route'
import type { QuestionRow } from './types'

const ANY = ''

interface QuestionListProps {
  rows: QuestionRow[]
}

function matches(row: QuestionRow, arm: string, label: string): boolean {
  if (label === ANY) return true
  const arms = arm === ANY ? Object.keys(row.labels) : [arm]
  return arms.some((name) => (label === 'unresolved' ? row.labels[name] === null : row.labels[name] === label))
}

/** The drill-down entry: every scope question with a label chip per arm, filterable. */
export function QuestionList({ rows }: QuestionListProps) {
  const [arm, setArm] = useState(ANY)
  const [label, setLabel] = useState(ANY)
  const arms = sortArms([...new Set(rows.flatMap((row) => Object.keys(row.labels)))])
  const shown = rows.filter((row) => matches(row, arm, label))
  return (
    <section className="panel">
      <div className="filters">
        <label>
          Arm{' '}
          <select value={arm} onChange={(event) => setArm(event.target.value)}>
            <option value={ANY}>Any arm</option>
            {arms.map((name) => (
              <option key={name} value={name}>{armName(name)}</option>
            ))}
          </select>
        </label>
        <label>
          Label{' '}
          <select value={label} onChange={(event) => setLabel(event.target.value)}>
            <option value={ANY}>Any label</option>
            {[...FINAL_LABELS, 'unresolved'].map((name) => (
              <option key={name} value={name}>{name.replace('_', ' ')}</option>
            ))}
          </select>
        </label>
        <span>{shown.length} of {rows.length} questions</span>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Question</th>
              <th>Company</th>
              {arms.map((name) => (
                <th key={name}>
                  <span className="swatch" style={{ background: armColor(name) }} /> {armName(name)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((row) => (
              <tr key={row.question_id}>
                <td>
                  <a className="question-link" href={questionHref(row.question_id)}>{row.question}</a>
                </td>
                <td>{row.company}</td>
                {arms.map((name) => (
                  <td key={name}><LabelChip label={row.labels[name] ?? null} /></td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
