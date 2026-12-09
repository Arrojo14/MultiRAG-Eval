import { ANSWERING_ARMS, armName, REMOVED_ARMS } from './arms'
import { ArmBarChart } from './charts/ArmBarChart'
import type { ArmDatum } from './charts/ArmBarChart'
import { BreakdownChart } from './charts/BreakdownChart'
import { BreakEvenChart } from './charts/BreakEvenChart'
import { PairedDifferenceChart } from './charts/PairedDifferenceChart'
import { Panel } from './charts/Panel'
import { QualityCostScatter } from './charts/QualityCostScatter'
import { CallsLedger } from './CallsLedger'
import { CorrectedKeyPanel } from './CorrectedKeyPanel'
import { ArmThreePanel, BlockedDecisionsPanel, JudgeAgreementPanel, YearMismatchPanel } from './DiagnosticsPanels'
import { ms, pct, usd } from './format'
import { headlineAccuracy } from './headline'
import type { HeadlineAccuracy } from './headline'
import { ProjectionPanel } from './ProjectionPanel'
import { correctedKeyOfRunArms, summaryOfRunArms, unrunArms } from './runArms'
import { SpendPanel } from './SpendPanel'
import { SummaryTables } from './SummaryTables'
import type { CallsGroup, CorrectedKey, RunSummary } from './types'

const PILOT_RUN = 'pilot'
const PILOT_PREPARATION_TITLE = 'Corpus preparation so far'
const FULL_PREPARATION_TITLE = 'Preparation cost'
const FOOTNOTE_MARK = '†'
const ATTRIBUTED_ARMS = new Set(['jev', 'jev_vertex'])
const FULL_CONTEXT_ARM = 'full_context'

interface ComparisonViewProps {
  summary: RunSummary
  /** The headline view's caption; null for a real run. */
  caption: string | null
  calls: CallsGroup[] | null
  correctedKey: CorrectedKey | null
}

function armData<T extends { arm: string }>(
  rows: T[],
  pick: (row: T) => number | null,
  extra?: (row: T) => number,
): ArmDatum[] {
  return rows.flatMap((row) => {
    const value = pick(row)
    return value === null ? [] : [{ arm: row.arm, value, extra: extra?.(row) }]
  })
}

function headlineLine(headline: HeadlineAccuracy[]): string {
  return headline
    .filter((row) => row.original !== null)
    .map((row) => `${armName(row.arm)} ${pct(row.accuracy)} (original key ${pct(row.original)})`)
    .join('; ')
}

function failedArms(summary: RunSummary): string {
  return summary.progress
    .filter((row) => row.failed > 0)
    .map((row) => `${armName(row.arm)}: ${row.failed} of ${row.stored}`)
    .join('; ')
}

/** The comparison view: quality, retrieval, cost, latency, spend, projection and the calls ledger. */
export function ComparisonView({ summary: runSummary, caption, calls, correctedKey: runKey }: ComparisonViewProps) {
  const unrun = unrunArms(runSummary)
  const summary = summaryOfRunArms(runSummary, unrun)
  const correctedKey = correctedKeyOfRunArms(runKey, unrun)
  const { quality, retrieval, cost_latency: cost } = summary
  const isPilot = summary.run_id === PILOT_RUN
  const failed = failedArms(summary)
  const answered = summary.progress.filter((row) => row.stored > 0)
  const removed = answered.filter((row) => REMOVED_ARMS.has(row.arm)).length
  const headline = headlineAccuracy(quality.arms, correctedKey)
  const notRescored = correctedKey !== null && headline.some((row) => row.original === null)
  const keyName = correctedKey ? 'corrected answer key' : 'answer key'
  return (
    <>
      <div className="banner">
        {caption && <p className="caption">{caption}</p>}
        {correctedKey && (
          <p>
            Strict accuracy under the corrected answer key (R22): {headlineLine(headline)}. {correctedKey.headline_caveat}
            {notRescored && ' The removed arms were not rescored and show their original-key accuracy.'}
          </p>
        )}
        <p>{quality.note}</p>
        <p className="muted">
          Run {summary.run_id}: {summary.question_count} questions over {summary.filings.length} filings. Price table of{' '}
          {summary.price_table_date}. {answered.length} of {ANSWERING_ARMS.length} arms have answers{removed > 0 && `, ${removed} of them removed from the code after the run (R21), their stored results kept`}.
        </p>
        {failed && <p>Answers stored with an error (judged as error): {failed}.</p>}
        {unrun.size > 0 && (
          <p className="muted">Not run in this run, so left out of every figure: {[...unrun].map(armName).join(', ')}.</p>
        )}
      </div>
      <h2 className="section-title">Quality</h2>
      <div className="grid">
        <Panel
          title="Strict accuracy"
          subtitle={
            correctedKey
              ? 'Share correct under the corrected answer key, with 95% Wilson interval; the dark tick marks the original-key value'
              : 'Share of final label correct, with 95% Wilson interval'
          }
          note={correctedKey?.headline_caveat}
        >
          <ArmBarChart
            data={headline.map((row) => ({
              arm: row.arm,
              value: row.accuracy,
              error: [row.accuracy - row.ciLow, row.ciHigh - row.accuracy],
              reference: row.original ?? undefined,
            }))}
            format={pct}
            domain={[0, 1]}
            referenceLabel="original key"
          />
        </Panel>
        <Panel
          title="Final labels"
          subtitle={`Share of each label per arm${correctedKey ? ', original key' : ''}; missing = not resolved yet`}
        >
          <BreakdownChart arms={quality.arms} />
        </Panel>
        <Panel
          title="Paired accuracy differences"
          subtitle={`A minus B with 95% bootstrap interval (10,000 resamples); an interval around 0 is no difference${correctedKey ? '. Original key; the corrected-key pairs are in the corrected-key panel' : ''}`}
        >
          <PairedDifferenceChart pairs={quality.pairs} />
        </Panel>
        <JudgeAgreementPanel quality={quality} />
      </div>
      {correctedKey && (
        <div className="grid wide-grid">
          <CorrectedKeyPanel data={correctedKey} />
        </div>
      )}
      <h2 className="section-title">Retrieval</h2>
      <div className="grid">
        <Panel
          title="Retrieval recall@10"
          subtitle="Candidates before reranking; JEV + BM25 (removed, R21) is the fused retrieval-only metric"
        >
          <ArmBarChart data={armData(retrieval, (row) => row.recall_at_10_share)} format={pct} domain={[0, 1]} />
        </Panel>
        <Panel title="Retrieval recall@5" subtitle="Context sent to the model">
          <ArmBarChart data={armData(retrieval, (row) => row.recall_at_5_share)} format={pct} domain={[0, 1]} />
        </Panel>
        <YearMismatchPanel rows={cost.year_mismatch} />
      </div>
      <h2 className="section-title">Cost and latency</h2>
      <div className="grid">
        <Panel
          title={isPilot ? PILOT_PREPARATION_TITLE : FULL_PREPARATION_TITLE}
          subtitle="Paid in preparation; the lighter segment is the embedding cost attributed from Hybrid RAG + Vertex reranker, included in the total"
          note={
            <>
              {FOOTNOTE_MARK} JEV and JEV + Vertex (removed, R21): {cost.preparation_note}
              <br />
              4M context window is its first cache warm-up; Hybrid RAG + Decisions reranker inherits Hybrid RAG + Vertex reranker.
            </>
          }
        >
          <ArmBarChart
            data={armData(
              cost.preparation,
              (row) => row.preparation_usd - (row.attributed_embed_sample_usd ?? 0),
              (row) => row.attributed_embed_sample_usd ?? 0,
            )}
            format={usd}
            extraLabel="attributed from Hybrid RAG + Vertex reranker"
            marked={ATTRIBUTED_ARMS}
            mark={FOOTNOTE_MARK}
          />
        </Panel>
        <Panel title="Cost per query" subtitle="Mean over questions, inherited stages included">
          <ArmBarChart data={armData(cost.per_query, (row) => row.per_query_usd)} format={usd} />
        </Panel>
        <Panel title="Latency, median" subtitle="End to end, warm questions, inherited stages included">
          <ArmBarChart data={armData(cost.latency, (row) => row.median_ms)} format={ms} />
        </Panel>
        <Panel title="Latency, p95" subtitle="Nearest rank, warm questions">
          <ArmBarChart data={armData(cost.latency, (row) => row.p95_ms)} format={ms} />
        </Panel>
        {!unrun.has(FULL_CONTEXT_ARM) && <ArmThreePanel line={cost.full_context} />}
        <BlockedDecisionsPanel rows={cost.blocked_decisions} />
        <Panel title="Break-even" subtitle="Total cost against number of queries; dots mark crossing points">
          <BreakEvenChart cost={cost} />
        </Panel>
        <Panel
          title="Quality against cost"
          subtitle={`Strict accuracy (${keyName}) with 95% interval, cost per query on a log axis`}
        >
          <QualityCostScatter headline={headline} perQuery={cost.per_query} />
        </Panel>
      </div>
      <h2 className="section-title">Spend{summary.projection ? ' and full-run projection' : ''}</h2>
      <div className="grid">
        <SpendPanel spend={summary.spend} />
        {summary.projection && <ProjectionPanel projection={summary.projection} />}
      </div>
      <h2 className="section-title">Every model call</h2>
      <CallsLedger groups={calls} />
      <SummaryTables summary={summary} headline={headline} />
    </>
  )
}
