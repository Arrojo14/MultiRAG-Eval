import { armName, sortArms } from './arms'
import { ms, NO_VALUE, pct, usd } from './format'
import type { HeadlineAccuracy } from './headline'
import type { RunSummary } from './types'

/** The numbers behind every chart, as tables (every value is reachable without hovering). */
export function SummaryTables({ summary, headline }: { summary: RunSummary; headline: HeadlineAccuracy[] }) {
  const { quality, retrieval, cost_latency: cost } = summary
  const hasCorrectedKey = headline.some((row) => row.original !== null)
  const arms = sortArms(quality.arms.map((item) => item.arm))
  return (
    <details className="table-view">
      <summary>Table view</summary>
      <div className="table-scroll">
        <table className="figures">
          <thead>
            <tr>
              <th>Arm</th><th>Answers stored (failed)</th><th>Strict accuracy{hasCorrectedKey && ' (corrected key)'}</th><th>95% CI</th>
              {hasCorrectedKey && <th>Original key</th>}
              <th>Agreement</th>
              <th>Preparation</th><th>Attributed</th><th>Per query</th><th>of which SubQ</th><th>of which Google</th>
              <th>Median</th><th>p95</th><th>Warm n</th>
            </tr>
          </thead>
          <tbody>
            {arms.map((arm) => {
              const item = quality.arms.find((row) => row.arm === arm)
              const accuracy = headline.find((row) => row.arm === arm)
              const progress = summary.progress.find((row) => row.arm === arm)
              const prep = cost.preparation.find((row) => row.arm === arm)
              const query = cost.per_query.find((row) => row.arm === arm)
              const latency = cost.latency.find((row) => row.arm === arm)
              return (
                <tr key={arm}>
                  <td>{armName(arm)}</td>
                  <td>{progress?.stored ?? 0} / {summary.question_count} ({progress?.failed ?? 0})</td>
                  <td>{pct(accuracy?.accuracy)}</td>
                  <td>{pct(accuracy?.ciLow)} to {pct(accuracy?.ciHigh)}</td>
                  {hasCorrectedKey && <td>{accuracy?.original == null ? 'not rescored' : pct(accuracy.original)}</td>}
                  <td>{pct(item?.judges_agree_share)}</td>
                  <td>{usd(prep?.preparation_usd)}</td>
                  <td>{usd(prep?.attributed_embed_sample_usd)}</td>
                  <td>{usd(query?.per_query_usd)}</td>
                  <td>{usd(query?.subq_usd)}</td>
                  <td>{usd(query?.google_usd)}</td>
                  <td>{ms(latency?.median_ms)}</td>
                  <td>{ms(latency?.p95_ms)}</td>
                  <td>{latency?.warm_n ?? NO_VALUE}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <h3>Retrieval</h3>
      <table className="figures">
        <thead>
          <tr><th>Arm</th><th>Questions</th><th>Recall@10</th><th>Hit@10</th><th>Recall@5</th><th>Hit@5</th></tr>
        </thead>
        <tbody>
          {sortArms(retrieval.map((row) => row.arm)).map((arm) => {
            const row = retrieval.find((item) => item.arm === arm)
            return (
              <tr key={arm}>
                <td>{armName(arm)}</td>
                <td>{row?.n}</td>
                <td>{pct(row?.recall_at_10_share)}</td>
                <td>{pct(row?.hit_at_10_share)}</td>
                <td>{pct(row?.recall_at_5_share)}</td>
                <td>{pct(row?.hit_at_5_share)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <h3>Paired accuracy difference (bootstrap)</h3>
      <table className="figures">
        <thead>
          <tr><th>A minus B</th><th>Difference</th><th>95% interval</th></tr>
        </thead>
        <tbody>
          {quality.pairs.map((row) => (
            <tr key={`${row.a}-${row.b}`}>
              <td>{armName(row.a)} minus {armName(row.b)}</td>
              <td>{pct(row.diff_share)}</td>
              <td>{pct(row.ci_low_share)} to {pct(row.ci_high_share)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h3>Break-even between arms</h3>
      <table className="figures">
        <thead>
          <tr><th>A against B</th><th>Queries where total cost crosses</th></tr>
        </thead>
        <tbody>
          {cost.break_even.map((row) => (
            <tr key={`${row.a}-${row.b}`}>
              <td>{armName(row.a)} against {armName(row.b)}</td>
              <td>{row.queries === null ? 'no crossing' : row.queries.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <StageTable summary={summary} arms={arms} />
    </details>
  )
}

function StageTable({ summary, arms }: { summary: RunSummary; arms: string[] }) {
  const rows = summary.cost_latency.stage_latency
  const stages = [...new Set(rows.map((row) => row.stage))]
  return (
    <>
      <h3>Median latency per stage (local stages included)</h3>
      <table className="figures">
        <thead>
          <tr><th>Stage</th>{arms.map((arm) => <th key={arm}>{armName(arm)}</th>)}</tr>
        </thead>
        <tbody>
          {stages.map((stage) => (
            <tr key={stage}>
              <td>{stage}</td>
              {arms.map((arm) => (
                <td key={arm}>{ms(rows.find((row) => row.arm === arm && row.stage === stage)?.median_ms)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
