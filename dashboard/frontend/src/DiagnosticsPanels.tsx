import { armName, sortArms } from './arms'
import { ArmBarChart } from './charts/ArmBarChart'
import { Panel } from './charts/Panel'
import { ms, NO_VALUE, pct, usd } from './format'
import { StatusChip } from './preparation/StatusChip'
import type { BlockedRow, FullContextLine, Quality, YearMismatchRow } from './types'

const BLOCKED_CHUNK_STAGE = 'jev_encode_chunk'
const BLOCKED_CHUNK_LIMIT = 0.05

/** Judge agreement, tie-breaks and disputed answers of the blind judging. */
export function JudgeAgreementPanel({ quality }: { quality: Quality }) {
  const perArm = quality.arms.flatMap((item) =>
    item.judges_agree_share === null ? [] : [{ arm: item.arm, value: item.judges_agree_share }],
  )
  return (
    <Panel
      title="Judge agreement"
      subtitle="Share of judged answers where Opus and Sonnet gave the same label"
      note={`Overall ${pct(quality.judges_agree_share)}; ${quality.tiebreak_verdicts} Haiku tie-break verdicts; ${quality.disputed} answers stay disputed (counted as not correct).`}
    >
      {perArm.length > 0 ? (
        <ArmBarChart data={perArm} format={pct} domain={[0, 1]} />
      ) : (
        <p className="muted">No answer has been judged yet.</p>
      )}
    </Panel>
  )
}

interface StatProps {
  label: string
  value: string
}

function Stat({ label, value }: StatProps) {
  return (
    <div className="stat">
      <span className="stat-value">{value}</span>
      <span className="muted small">{label}</span>
    </div>
  )
}

/** The 4M context window's cold call and cache re-warms, kept out of the warm-latency figures. */
export function ArmThreePanel({ line }: { line: FullContextLine }) {
  return (
    <Panel
      title="4M context window cache: cold call and re-warms"
      subtitle="The first warm_cache call primes the cached prefix; a re-warm is a question whose prefix was no longer cached"
      note="The cold call is preparation, not part of the latency figures. A re-warm's answer counts for quality; its cost and time are on this line."
    >
      <div className="stats">
        <Stat label="cold call" value={ms(line.cold_call_ms)} />
        <Stat label="cold-call cost" value={usd(line.cold_call_usd)} />
        <Stat label="re-warms" value={String(line.rewarm_count)} />
        <Stat label="re-warm cost" value={usd(line.rewarm_usd)} />
      </div>
    </Panel>
  )
}

/** Blocked share of the Decisions calls per stage; a chunk share above 5% is reported. */
export function BlockedDecisionsPanel({ rows }: { rows: BlockedRow[] }) {
  return (
    <Panel
      title="Blocked Decisions share"
      subtitle="Calls to gemini-decision-1 that the API blocked, per stage; a blocked input gets a neutral vector"
      note="More than 5% of chunks blocked is reported, never an abort."
    >
      {rows.length === 0 ? (
        <p className="muted">No Decisions call has been recorded yet.</p>
      ) : (
        <table className="figures">
          <thead>
            <tr><th>Stage</th><th>Blocked</th><th>Calls</th><th>Share</th><th></th></tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.stage}>
                <td>{row.stage}</td>
                <td>{row.blocked}</td>
                <td>{row.total}</td>
                <td>{pct(row.blocked_share)}</td>
                <td>
                  {row.stage === BLOCKED_CHUNK_STAGE && (
                    <StatusChip
                      status={row.blocked_share > BLOCKED_CHUNK_LIMIT ? 'fail' : 'pass'}
                      text={row.blocked_share > BLOCKED_CHUNK_LIMIT ? 'above 5%' : 'within 5%'}
                    />
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Panel>
  )
}

/** Questions that name only years other than their filing's, against the rest. */
export function YearMismatchPanel({ rows }: { rows: YearMismatchRow[] }) {
  const arms = sortArms([...new Set(rows.map((row) => row.arm))])
  const find = (arm: string, subset: YearMismatchRow['subset']) =>
    rows.find((row) => row.arm === arm && row.subset === subset)
  const mismatchCount = find(arms[0], 'year_mismatch')?.n ?? 0
  return (
    <Panel
      title="Year-mismatch diagnostic"
      subtitle={`${mismatchCount} questions name a year other than their filing's fiscal year; accuracy and recall@10 beside the other questions`}
      note="JEV + BM25 (removed, R21) has recall only: it gives no answers."
    >
      <table className="figures">
        <thead>
          <tr>
            <th>Arm</th>
            <th>Mismatch n</th><th>Accuracy</th><th>Recall@10</th>
            <th>Other n</th><th>Accuracy</th><th>Recall@10</th>
          </tr>
        </thead>
        <tbody>
          {arms.map((arm) => {
            const mismatch = find(arm, 'year_mismatch')
            const other = find(arm, 'others')
            return (
              <tr key={arm}>
                <td>{armName(arm)}</td>
                <td>{mismatch?.n ?? NO_VALUE}</td>
                <td>{mismatch?.n ? pct(mismatch.accuracy_share) : NO_VALUE}</td>
                <td>{pct(mismatch?.recall_at_10_share)}</td>
                <td>{other?.n ?? NO_VALUE}</td>
                <td>{other?.n ? pct(other.accuracy_share) : NO_VALUE}</td>
                <td>{pct(other?.recall_at_10_share)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </Panel>
  )
}
