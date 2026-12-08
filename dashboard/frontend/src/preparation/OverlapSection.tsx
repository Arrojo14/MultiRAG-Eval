import { Panel } from '../charts/Panel'
import { pct, tokens } from '../format'
import type { PreparationOverview } from '../preparationTypes'

/** Questions 2 and 3: whether chunks overlap, and why not, with the boundaries that still cut text. */
export function OverlapSection({ overview }: { overview: PreparationOverview }) {
  const { rules, totals } = overview
  const boundaries = totals.boundaries
  const boundaryCount = Object.values(boundaries).reduce((sum, count) => sum + count, 0)
  const midSentence = boundaries.open_page_break + boundaries.token_cut
  return (
    <section className="prep-section">
      <h2>2 and 3. Overlap between chunks</h2>
      <div className="grid">
        <Panel title="2. Do we use overlap?">
          <p className="answer-line">
            <b>No.</b> Overlap is {rules.overlap_tokens} tokens: corpus/chunking.py closes a chunk and starts the next one
            with the following block, and never copies the end of one chunk into the next.
          </p>
          <ul className="rules">
            <li>
              Measured now: {tokens(totals.traced_pages)} of {tokens(totals.pages)} pages have all their text found in their
              chunks in order, each piece once (the page view above shows it). The one reordering: page numbers and running
              headers or footers that sat inside a sentence joined across a page break are moved after it.
            </li>
            <li>
              The one repeat by design: a table split for passing the cap repeats its header and separator rows on every
              piece. {tokens(totals.repeated_table_heads)} chunks open with the same header rows as the previous chunk's
              last table (this count also catches a new table that happens to have identical header rows).
            </li>
            <li>
              Every chunk also starts with its own metadata line (company, form, period, section). That is context
              added to each chunk, not text shared with a neighbour.
            </li>
          </ul>
        </Panel>
        <Panel title="3. Why not?">
          <p className="answer-line">
            <b>Chunks follow the document's structure.</b> We do not use overlap because chunks are not cut at a fixed
            size: they follow the document's structure (headings, paragraphs, tables), so boundaries fall between blocks
            and information is not split between chunks.
          </p>
          <p>
            Measured now, {tokens(midSentence)} of {tokens(boundaryCount)} chunk boundaries ({pct(boundaryCount ? midSentence / boundaryCount : null)})
            cut a sentence: {tokens(boundaries.open_page_break)} where a paragraph runs on to the next PDF page but could not be
            joined to its continuation (the next page opens with a heading or a table, or the join would pass the cap),
            and {tokens(boundaries.token_cut)} where a single sentence passed the cap and was cut
            by tokens. Another {tokens(boundaries.table_split)} split a table that passed the cap by rows, each piece
            repeating the table's header rows, and {tokens(boundaries.sentence_split)} split an oversized paragraph at a
            sentence end.
          </p>
          <p className="muted small">
            A page-break boundary counts as a cut sentence when the last paragraph before it, skipping page numbers and
            running footers of up to {rules.furniture_max_words} words, does not end with . ! ? or :.
          </p>
        </Panel>
      </div>
    </section>
  )
}
