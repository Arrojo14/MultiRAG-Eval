import { ChunkTokenHistogram } from '../charts/ChunkTokenHistogram'
import { Panel } from '../charts/Panel'
import { tokens } from '../format'
import type { PreparationOverview } from '../preparationTypes'
import { StatusChip } from './StatusChip'

interface FlowStepProps {
  title: string
  detail: string
  file: string
  status: 'pass' | 'pending'
  statusText: string
}

function FlowStep({ title, detail, file, status, statusText }: FlowStepProps) {
  return (
    <li className="flow-step">
      <strong>{title}</strong>
      <span>{detail}</span>
      <code>{file}</code>
      <StatusChip status={status} text={statusText} />
    </li>
  )
}

/** Question 1: the pipeline from PDF to chunks to index, with the chunker's real rules. */
export function PipelineSection({ overview }: { overview: PreparationOverview }) {
  const { rules, totals, index } = overview
  const separator = JSON.stringify(rules.block_separator)
  return (
    <section className="prep-section">
      <h2>1. What is the chunking process?</h2>
      <p className="muted">
        One parse is shared by every arm. The retrieval arms get chunks; the full-context arm gets the same parsed
        pages rendered whole (section 5).
      </p>
      <ol className="flow">
        <FlowStep
          title="PDF filings"
          detail={`${totals.filings} filings, ${tokens(totals.pages)} pages`}
          file="data/raw/pdfs/{doc}.pdf"
          status="pass"
          statusText="fetched"
        />
        <FlowStep
          title="Parse per page"
          detail={`pymupdf4llm, page_chunks=True; ${tokens(totals.page_tokens)} ${rules.tokenizer} tokens, ${totals.empty_pages} empty pages`}
          file="data/parsed/{doc}.pages.jsonl"
          status="pass"
          statusText="parsed"
        />
        <FlowStep
          title="Split into blocks"
          detail="heading = a line starting with #; table = consecutive lines starting with |; paragraph = any other run of lines up to a blank line"
          file="corpus/chunking.py _split_page"
          status="pass"
          statusText="deterministic"
        />
        <FlowStep
          title="Pack blocks into chunks"
          detail={`${tokens(totals.chunks)} chunks, median ${totals.median_tokens} tokens, largest ${totals.max_tokens}`}
          file="data/chunks/chunks.jsonl"
          status="pass"
          statusText="chunked"
        />
        <FlowStep
          title="Embed (paid)"
          detail={`gemini-embedding-2, text "title: {header} | text: {body}"; ${tokens(index.embedded_chunks)} of ${tokens(index.scope_chunks)} embedded`}
          file="data/benchmark.sqlite, table embeddings"
          status={index.embedded_chunks === index.scope_chunks ? 'pass' : 'pending'}
          statusText={index.embedded_chunks > 0 ? `${tokens(index.embedded_chunks)} embedded` : 'not run yet'}
        />
        <FlowStep
          title="JEV-encode (removed, R21; stored)"
          detail={`gemini-decision-1 asks the frozen parameters of every chunk; ${tokens(index.jev_encoded_chunks)} of ${tokens(index.scope_chunks)} encoded, ${tokens(index.jev_blocked_chunks)} blocked (stored neutral)`}
          file="data/benchmark.sqlite, table jev_vectors"
          status={index.jev_encoded_chunks === index.scope_chunks ? 'pass' : 'pending'}
          statusText={index.jev_encoded_chunks > 0 ? `${tokens(index.jev_encoded_chunks)} encoded` : 'not run yet'}
        />
        <FlowStep
          title="Index in LanceDB"
          detail="table chunks: vector search + BM25 full-text, fused with weighted RRF, 90% semantic by default (not Chroma); rebuilt by every prepare"
          file="data/lancedb/"
          status={index.built ? 'pass' : 'pending'}
          statusText={index.built ? 'built' : 'not built yet'}
        />
      </ol>
      <div className="grid">
        <Panel title="Packing rules" subtitle="Constants and logic of corpus/chunking.py, read from the code">
          <ul className="rules">
            <li>Tokenizer: {rules.tokenizer} (tiktoken). Every count below includes the one-line header.</li>
            <li>Target about <b>{rules.target_tokens}</b> tokens: adding a block that would pass it closes the chunk first.</li>
            <li>
              Exception: a chunk under <b>{rules.min_tokens}</b> tokens keeps taking blocks up to the hard cap of{' '}
              <b>{rules.hard_cap_tokens}</b> (below the Vertex ranker's 1,024-token record limit).
            </li>
            <li>
              A heading, or a new page, starts a new chunk only once the current one has at least{' '}
              <b>{rules.break_min_tokens}</b> tokens; below that the chunk runs on into the next page (
              {tokens(totals.multi_page_chunks)} chunks span two or more pages).
            </li>
            <li>
              A paragraph that a page break cuts mid-sentence is joined to its continuation on the next page, so the
              sentence reads whole; page numbers and running headers or footers (paragraphs of up to{' '}
              {rules.furniture_max_words} words) between the two halves move after it. If the join would pass the hard
              cap, the chunk closes at the page break instead.
            </li>
            <li>A table stays whole unless it alone passes the cap; then it is split by rows and every piece repeats the header and separator rows.</li>
            <li>A paragraph alone over the cap is split at sentence ends, then by tokens.</li>
            <li>
              The header's Section is the latest heading the chunk holds, or the heading in force at its first block when
              it holds none.
            </li>
            <li>Blocks inside a chunk are joined with {separator}. Overlap between chunks: {rules.overlap_tokens} tokens (section 2).</li>
          </ul>
        </Panel>
        <Panel title="Metadata kept on every chunk" subtitle="Chunk record in chunks.jsonl (schemas.Chunk)">
          <p className="mono-list">{rules.chunk_fields.join(', ')}</p>
          <p className="muted small">Header line prepended to the body (section capped at {rules.section_max_chars} characters):</p>
          <pre className="code-line">{rules.header_example}</pre>
          <p className="muted small">Id: <code>{rules.chunk_id_example}</code> = doc_name # 4-digit ordinal. Pages are 0-based and inclusive.</p>
        </Panel>
      </div>
      <Panel
        title="Chunk size distribution"
        subtitle={`${tokens(totals.chunks)} chunks in 50-token bins; ${tokens(totals.chunks_over_target)} pass the target, ${tokens(totals.chunks_under_min)} stay under the minimum`}
        note={`Why chunks close, judged from the chunk after each one: ${tokens(totals.chunk_ends.heading)} before a heading, ${tokens(totals.chunk_ends.page)} at a page boundary, ${tokens(totals.chunk_ends.size)} on size. Headings and page breaks close a chunk once it has ${rules.break_min_tokens} tokens, so most chunks end close to the target.`}
      >
        <ChunkTokenHistogram
          bins={overview.histogram}
          minTokens={rules.min_tokens}
          targetTokens={rules.target_tokens}
          capTokens={rules.hard_cap_tokens}
        />
      </Panel>
    </section>
  )
}
