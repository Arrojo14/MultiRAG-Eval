import { useRef, useState } from 'react'
import { useFetch } from '../api'
import type { PageRef, PreparationOverview } from '../preparationTypes'
import { CoverageSection, FilingCoveragePanel } from './CoverageSection'
import { EvidenceSection } from './EvidenceSection'
import { FullContextSection } from './FullContextSection'
import { OverlapSection } from './OverlapSection'
import { PageExplorer } from './PageExplorer'
import { PipelineSection } from './PipelineSection'

/** How documents are prepared before they reach the models: chunks, index and full context. */
export function PreparationView() {
  const overview = useFetch<PreparationOverview>('/api/preparation/overview')
  const [chosenPage, setChosenPage] = useState<PageRef | null>(null)
  const explorer = useRef<HTMLDivElement>(null)
  const data = overview.data
  const page = chosenPage ?? data?.default_page ?? null
  const openPage = (target: PageRef) => {
    setChosenPage(target)
    explorer.current?.scrollIntoView({ behavior: 'smooth' })
  }
  return (
    <div className="preparation">
      <div className="banner">
        <p>
          How the corpus is prepared before any model sees it: cut into chunks for the retrieval arms, and
          rendered whole for the full-context arm (SubQ). Every number below is computed now from the files in
          data/ and benchmark/ and from benchmark.sqlite; nothing here calls a paid API.
        </p>
      </div>
      {overview.error && <p className="error">Could not load the corpus overview: {overview.error}</p>}
      {!data && !overview.error && <p className="muted">Measuring the corpus…</p>}
      {data && (
        <>
          <PipelineSection overview={data} />
          <div ref={explorer}>
            <PageExplorer filings={data.filings} page={page} onPageChange={setChosenPage} />
          </div>
          <OverlapSection overview={data} />
          <CoverageSection overview={data} />
          <FullContextSection />
          <EvidenceSection onOpenPage={openPage} />
          <FilingCoveragePanel filings={data.filings} />
        </>
      )}
    </div>
  )
}
