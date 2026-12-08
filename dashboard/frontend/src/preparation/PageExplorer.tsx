import { useState } from 'react'
import type { ReactNode } from 'react'
import { useFetch } from '../api'
import { tokens } from '../format'
import type { ChunkCard, FilingCoverage, PageRef, PageTrace } from '../preparationTypes'

const TONES = ['tone-a', 'tone-b']

function pageUrl(page: PageRef): string {
  return `/api/preparation/pages/${encodeURIComponent(page.doc_name)}/${page.page_index}`
}

function shortId(chunkId: string): string {
  return chunkId.slice(chunkId.lastIndexOf('#'))
}

/** The page text with every chunk's share marked, and a label where each chunk starts on it. */
function TracedText({ trace, active, onHover }: { trace: PageTrace; active: string | null; onHover: (id: string | null) => void }) {
  const tone = new Map(trace.chunks.map((chunk, index) => [chunk.chunk_id, TONES[index % TONES.length]]))
  const tokensById = new Map(trace.chunks.map((chunk) => [chunk.chunk_id, chunk.tokens]))
  const nodes: ReactNode[] = []
  const labelled = new Set<string>()
  let position = 0
  trace.segments.forEach((segment, index) => {
    if (segment.start > position) nodes.push(<span key={`gap-${index}`}>{trace.text.slice(position, segment.start)}</span>)
    const first = !labelled.has(segment.chunk_id)
    labelled.add(segment.chunk_id)
    const classes = ['seg', tone.get(segment.chunk_id), active === segment.chunk_id ? 'active' : ''].join(' ')
    nodes.push(
      <mark
        key={`seg-${index}`}
        className={classes}
        onMouseEnter={() => onHover(segment.chunk_id)}
        onMouseLeave={() => onHover(null)}
      >
        {first && (
          <span className="seg-label">
            {shortId(segment.chunk_id)} · {tokensById.get(segment.chunk_id)} tok
          </span>
        )}
        {trace.text.slice(segment.start, segment.end)}
      </mark>,
    )
    position = segment.end
  })
  if (position < trace.text.length) nodes.push(<span key="tail">{trace.text.slice(position)}</span>)
  return <pre className="traced">{nodes}</pre>
}

function ChunkCardView({ chunk, tone, active, onHover }: { chunk: ChunkCard; tone: string; active: boolean; onHover: (id: string | null) => void }) {
  const spansPages = chunk.page_start !== chunk.page_end
  return (
    <div
      className={`chunk-card ${tone}${active ? ' active' : ''}`}
      onMouseEnter={() => onHover(chunk.chunk_id)}
      onMouseLeave={() => onHover(null)}
    >
      <div className="chunk-card-head">
        <code>{chunk.chunk_id}</code>
        <span>{chunk.tokens} tokens</span>
      </div>
      <div className="muted small">
        pages {chunk.page_start}
        {spansPages ? ` to ${chunk.page_end}` : ''} (0-based){spansPages ? '; only its share of this page is shaded' : ''}
      </div>
      <div className="muted small">Section: {chunk.section || '(none yet)'}</div>
      <details>
        <summary>Text as stored (header + body)</summary>
        <pre className="chunk-text">{`${chunk.header}\n${chunk.body}`}</pre>
      </details>
      <details>
        <summary>Text embedded for the vector index</summary>
        <pre className="chunk-text">{chunk.embedding_text}</pre>
      </details>
      <details>
        <summary>Excerpt sent to SubQ when retrieved</summary>
        <pre className="chunk-text">{chunk.excerpt_text}</pre>
      </details>
    </div>
  )
}

interface PageExplorerProps {
  filings: FilingCoverage[]
  page: PageRef | null
  onPageChange: (page: PageRef) => void
}

/** A real filing page: the PDF, its parsed text with chunk boundaries, and the chunks cut from it. */
export function PageExplorer({ filings, page, onPageChange: setPage }: PageExplorerProps) {
  const [active, setActive] = useState<string | null>(null)
  const trace = useFetch<PageTrace>(page ? pageUrl(page) : null)
  if (!page) return null
  const filing = filings.find((item) => item.doc_name === page.doc_name)
  const lastPage = (filing?.pages ?? 1) - 1
  const goTo = (pageIndex: number) => setPage({ ...page, page_index: Math.min(Math.max(pageIndex, 0), lastPage) })
  const data = trace.data
  return (
    <section className="prep-section">
      <h3 className="section-subtitle">A real page, from PDF to parsed text to chunks</h3>
      <div className="filters">
        <label>
          Filing{' '}
          <select value={page.doc_name} onChange={(event) => setPage({ doc_name: event.target.value, page_index: 0 })}>
            {filings.map((item) => (
              <option key={item.doc_name} value={item.doc_name}>
                {item.doc_name} ({item.pages} pages)
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => goTo(page.page_index - 1)} disabled={page.page_index === 0}>Previous page</button>
        <label>
          Page index{' '}
          <input
            type="number"
            min={0}
            max={lastPage}
            value={page.page_index}
            onChange={(event) => goTo(Number(event.target.value))}
          />{' '}
          of {lastPage} (PDF page {page.page_index + 1})
        </label>
        <button type="button" onClick={() => goTo(page.page_index + 1)} disabled={page.page_index === lastPage}>Next page</button>
      </div>
      {trace.error && <p className="error">Could not load the page: {trace.error}</p>}
      {data && (
        <div className={`page-explorer${trace.loading ? ' refetching' : ''}`}>
          <div className="panel">
            <h3>Original PDF page</h3>
            <p className="subtitle">Rendered locally from data/raw/pdfs/{data.doc_name}.pdf; click to enlarge</p>
            {data.has_pdf ? (
              <a href={`${pageUrl(page)}/image`} target="_blank" rel="noreferrer" title="Open the page image full size">
                <img className="pdf-page" src={`${pageUrl(page)}/image`} alt={`${data.doc_name}, PDF page ${data.page_index + 1}`} />
              </a>
            ) : (
              <p className="muted">The PDF is not on disk.</p>
            )}
          </div>
          <div className="panel">
            <h3>Parsed markdown, with chunk boundaries</h3>
            <p className="subtitle">
              {tokens(data.page_tokens)} tokens on this page; {tokens(data.traced_characters)} of {tokens(data.characters)} non-blank
              characters found in its {data.chunks.length} chunk{data.chunks.length === 1 ? '' : 's'}
            </p>
            {data.text.trim() ? (
              <TracedText trace={data} active={active} onHover={setActive} />
            ) : (
              <p className="muted">This page parsed to no text, so no chunk holds it.</p>
            )}
            <p className="note">
              Shading alternates per chunk. The dashboard finds each chunk block in the page text in order; unshaded text
              would be text no chunk holds.
            </p>
          </div>
          <div className="panel">
            <h3>Chunks cut from this page</h3>
            <p className="subtitle">Hover a chunk to find it in the text</p>
            {data.chunks.map((chunk, index) => (
              <ChunkCardView
                key={chunk.chunk_id}
                chunk={chunk}
                tone={TONES[index % TONES.length]}
                active={active === chunk.chunk_id}
                onHover={setActive}
              />
            ))}
          </div>
        </div>
      )}
    </section>
  )
}
