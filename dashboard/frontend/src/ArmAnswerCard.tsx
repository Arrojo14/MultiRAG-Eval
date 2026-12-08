import { armColor, armName, RETRIEVAL_ONLY_ARM } from './arms'
import { ms, score, tokens, usd } from './format'
import { LabelChip } from './LabelChip'
import type { ArmAnswerDetail, CallDetail, RetrievedChunk, Verdict } from './types'

const RETRIEVAL_STAGES: { key: 'candidates' | 'context'; title: string }[] = [
  { key: 'candidates', title: 'Candidates (before reranking)' },
  { key: 'context', title: 'Context sent to the model' },
]

/** One arm's answer to a question: answer, judging, retrieved chunks and timed calls. */
export function ArmAnswerCard({ arm, detail }: { arm: string; detail: ArmAnswerDetail }) {
  return (
    <section className="arm-card" style={{ borderLeftColor: armColor(arm) }}>
      <h3>
        {armName(arm)}
        {arm !== RETRIEVAL_ONLY_ARM && <LabelChip label={detail.final_label} />}
        {detail.method && <span className="muted">{detail.method}</span>}
        {arm !== RETRIEVAL_ONLY_ARM && (
          <span className="muted">{ms(detail.e2e_ms)} end to end, {usd(detail.cost_usd)}</span>
        )}
      </h3>
      {arm === RETRIEVAL_ONLY_ARM ? (
        <p className="muted">
          Retrieval only: the fused ranking of the JEV top 20 and the BM25 top 20 (RRF, k = 60). No answer, no paid call.
        </p>
      ) : (
        <div className="answer">
          <pre>{detail.answer_text ?? '(no answer)'}</pre>
          {detail.error && <p className="error">Error: {detail.error}</p>}
          {detail.finish_reason && <p className="muted">Finish reason: {detail.finish_reason}</p>}
          {detail.cache_state === 'rewarm' && (
            <p className="muted">Cache re-warm: the cached prefix had expired, so this call paid for the whole prompt.</p>
          )}
        </div>
      )}
      <VerdictTable verdicts={detail.verdicts} />
      {RETRIEVAL_STAGES.map(({ key, title }) =>
        detail.retrievals[key].length > 0 ? (
          <div key={key}>
            <h4>{title}</h4>
            {detail.retrievals[key].map((chunk) => (
              <ChunkRow key={chunk.chunk_id} chunk={chunk} />
            ))}
          </div>
        ) : null,
      )}
      <CallTable calls={detail.calls} />
    </section>
  )
}

function VerdictTable({ verdicts }: { verdicts: Verdict[] }) {
  if (verdicts.length === 0) return null
  return (
    <>
      <h4>Judges</h4>
      <table>
        <tbody>
          {verdicts.map((verdict) => (
            <tr key={`${verdict.round}-${verdict.judge}`}>
              <td>{verdict.judge} ({verdict.round})</td>
              <td><LabelChip label={verdict.label} /></td>
              <td>{verdict.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}

function ChunkRow({ chunk }: { chunk: RetrievedChunk }) {
  const [first, last] = chunk.pages
  return (
    <details className={chunk.gold_hit ? 'chunk gold' : 'chunk'}>
      <summary>
        #{chunk.rank} {chunk.doc_name} pages {first}
        {last === first ? '' : ` to ${last}`}, score {score(chunk.score)}{' '}
        {chunk.gold_hit && <span className="gold-badge">gold page hit</span>}
      </summary>
      <div className="body">
        <p className="muted">{chunk.header}</p>
        <pre>{chunk.body}</pre>
      </div>
    </details>
  )
}

function CallTable({ calls }: { calls: CallDetail[] }) {
  if (calls.length === 0) return null
  return (
    <>
      <h4>Timed and costed calls</h4>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Stage</th><th>Provider / model</th><th>Phase</th><th>Items</th><th>Input</th><th>Cached</th>
              <th>Output</th><th>o200k</th><th>Cost</th><th>Duration</th><th>Status</th>
            </tr>
          </thead>
          <tbody>
            {calls.map((call, index) => (
              <tr key={index} className={call.inherited ? 'inherited' : undefined}>
                <td>{call.stage}{call.inherited ? ' (inherited)' : ''}</td>
                <td>{call.provider} / {call.model}</td>
                <td>{call.phase}</td>
                <td>{call.items}</td>
                <td>{tokens(call.tokens_in)}</td>
                <td>{tokens(call.tokens_cached)}</td>
                <td>{tokens(call.tokens_out)}</td>
                <td>{tokens(call.o200k_tokens)}</td>
                <td>{usd(call.cost_usd)}</td>
                <td>{ms(call.duration_ms)}</td>
                <td>{call.status}{call.error ? `: ${call.error}` : ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
