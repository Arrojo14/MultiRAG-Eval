"""Pure structure-aware chunker."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from multirag_eval.corpus.financebench import Document
from multirag_eval.corpus.rendering import render_chunk_header
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.schemas import Chunk, ParsedPage

TARGET_TOKENS = 600
MIN_TOKENS = 200
BREAK_MIN_TOKENS = 560
HARD_CAP_TOKENS = 960
SECTION_MAX_CHARS = 120
FURNITURE_MAX_WORDS = 8
SENTENCE_ENDS = ".!?:"
BLOCK_SEPARATOR = "\n\n"
JOIN_SEPARATOR = " "
HEADING = "heading"
TABLE = "table"
PARAGRAPH = "paragraph"
_SENTENCE_END = re.compile(r"(?<=\.) (?=[A-Z])")
_TRAILING_MARKUP = re.compile(r"(</?\w+>|[\s*_)\]\"'”’])+$")
_TABLE_SEPARATOR_ROW = re.compile(r"^\|[\s:|-]*-[\s:|-]*\|?$")
_SECTION_DECORATION = "#*_ \t"


@dataclass(frozen=True)
class _Block:
    """A heading, table or paragraph; a paragraph joined across a page break spans two pages."""

    kind: str
    text: str
    page_start: int
    page_end: int


def chunk_filing(
    pages: Sequence[ParsedPage], document: Document, counter: TokenCounter
) -> list[Chunk]:
    """Cut a parsed filing into retrieval chunks of about `TARGET_TOKENS`.

    Headings and page boundaries start a new chunk once the current one has `BREAK_MIN_TOKENS`;
    a paragraph cut by a page break is joined to its continuation on the next page, with the page
    furniture between them moved after it; tables stay whole unless one alone passes the cap, and
    then repeat their header rows. The header names the latest heading the chunk holds.

    Args:
        pages: The filing's parsed pages in page order.
        document: The filing's metadata, used in every chunk header.
        counter: o200k counter; every chunk's `text` stays within `HARD_CAP_TOKENS`.

    Returns:
        The chunks in document order, numbered from 0.
    """
    packer = _Packer(document, counter)
    for page in pages:
        packer.add_page(_split_page(page))
    return packer.finish()


def is_page_furniture(text: str) -> bool:
    """Tell whether a paragraph is short enough to be a page number, running header or footer.

    Args:
        text: A paragraph block.

    Returns:
        True for a paragraph of at most `FURNITURE_MAX_WORDS` words.
    """
    return len(text.split()) <= FURNITURE_MAX_WORDS


def ends_sentence(text: str) -> bool:
    """Tell whether a paragraph ends with one of `SENTENCE_ENDS`, past trailing markup.

    Args:
        text: A paragraph block.

    Returns:
        True when the last visible character closes a sentence.
    """
    return _TRAILING_MARKUP.sub("", text.rstrip())[-1:] in tuple(SENTENCE_ENDS)


class _Packer:
    """Pack blocks into chunks in reading order."""

    def __init__(self, document: Document, counter: TokenCounter) -> None:
        self._document = document
        self._counter = counter
        self._chunks: list[Chunk] = []
        self._blocks: list[_Block] = []
        self._tokens = 0
        self._section = ""
        self._chunk_section = ""

    def add_page(self, blocks: Sequence[_Block]) -> None:
        """Add one page's blocks, finishing a cut sentence first and flushing at the page break."""
        if not blocks:
            return
        if self._blocks:
            blocks = self._join_continuation(blocks)
            self._flush_when_at_least(BREAK_MIN_TOKENS)
        for block in blocks:
            self._add(block)

    def finish(self) -> list[Chunk]:
        """Flush the last chunk and return every chunk."""
        self._flush_when_at_least(0)
        return self._chunks

    def _add(self, block: _Block) -> None:
        """Add one block, flushing at headings and the size limits."""
        if block.kind == HEADING:
            self._flush_when_at_least(BREAK_MIN_TOKENS)
            self._section = block.text.strip(_SECTION_DECORATION)[:SECTION_MAX_CHARS].strip()
        for piece in self._fit(block):
            self._add_piece(piece)

    def _join_continuation(self, blocks: Sequence[_Block]) -> list[_Block]:
        """Join a cut paragraph to its continuation within the cap; return the blocks to add."""
        cut = self._cut_paragraph_index()
        lead = _count_leading_furniture(blocks)
        if cut is None or lead == len(blocks) or blocks[lead].kind != PARAGRAPH:
            return list(blocks)
        opened, continuation = self._blocks[cut], blocks[lead]
        joined = _Block(
            PARAGRAPH,
            f"{opened.text}{JOIN_SEPARATOR}{continuation.text}",
            opened.page_start,
            continuation.page_end,
        )
        candidate = [*self._blocks[:cut], joined, *self._blocks[cut + 1 :]]
        tokens = self._measure(candidate, self._chunk_section)
        if tokens > HARD_CAP_TOKENS:
            return list(blocks)
        self._blocks, self._tokens = candidate, tokens
        return [*blocks[:lead], *blocks[lead + 1 :]]

    def _cut_paragraph_index(self) -> int | None:
        """Return the index of the chunk's last paragraph, past furniture, if it ends open."""
        for index in range(len(self._blocks) - 1, -1, -1):
            block = self._blocks[index]
            if block.kind != PARAGRAPH:
                return None
            if not is_page_furniture(block.text):
                return None if ends_sentence(block.text) else index
        return None

    def _add_piece(self, piece: _Block) -> None:
        """Append a block that fits the cap alone, flushing first when the chunk is full."""
        section = self._section if piece.kind == HEADING else self._chunk_section
        if self._blocks:
            combined = self._measure([*self._blocks, piece], section)
            keeps_small_chunk = self._tokens < MIN_TOKENS and combined <= HARD_CAP_TOKENS
            if combined <= TARGET_TOKENS or keeps_small_chunk:
                self._blocks.append(piece)
                self._tokens = combined
                self._chunk_section = section
                return
            self._flush_when_at_least(0)
        self._chunk_section = self._section
        self._blocks = [piece]
        self._tokens = self._measure(self._blocks, self._chunk_section)

    def _fit(self, block: _Block) -> list[_Block]:
        """Split a block that would not fit the cap alone under the current section."""
        if self._measure([block], self._section) <= HARD_CAP_TOKENS:
            return [block]
        header = render_chunk_header(self._document, self._section)
        limit = HARD_CAP_TOKENS - self._counter.count(f"{header}\n")
        split = _split_table if block.kind == TABLE else _split_paragraph
        return [
            _Block(block.kind, text, block.page_start, block.page_end)
            for text in split(block.text, limit, self._counter)
        ]

    def _flush_when_at_least(self, min_tokens: int) -> None:
        """Close the current chunk if it has blocks and at least `min_tokens`."""
        if not self._blocks or self._tokens < min_tokens:
            return
        header = render_chunk_header(self._document, self._chunk_section)
        body = BLOCK_SEPARATOR.join(block.text for block in self._blocks)
        ordinal = len(self._chunks)
        self._chunks.append(
            Chunk(
                chunk_id=f"{self._document.doc_name}#{ordinal:04d}",
                doc_name=self._document.doc_name,
                ordinal=ordinal,
                company=self._document.company,
                form=self._document.form,
                period=self._document.period,
                section=self._chunk_section,
                page_start=self._blocks[0].page_start,
                page_end=max(block.page_end for block in self._blocks),
                header=header,
                body=body,
                text=f"{header}\n{body}",
                tokens=self._tokens,
            )
        )
        self._blocks = []
        self._tokens = 0

    def _measure(self, blocks: Sequence[_Block], section: str) -> int:
        """Count the tokens of the chunk text these blocks would make."""
        header = render_chunk_header(self._document, section)
        body = BLOCK_SEPARATOR.join(block.text for block in blocks)
        return self._counter.count(f"{header}\n{body}")


def _split_page(page: ParsedPage) -> list[_Block]:
    """Split a page's markdown into heading, table and paragraph blocks."""
    blocks: list[_Block] = []
    kind, lines = "", []
    for line in page.markdown.split("\n"):
        line = line.rstrip()
        stripped = line.lstrip()
        line_kind = _classify_line(stripped)
        if lines and (not stripped or line_kind != kind or kind == HEADING):
            blocks.append(_Block(kind, "\n".join(lines), page.page_index, page.page_index))
            lines = []
        if stripped:
            kind = line_kind
            lines.append(line)
    if lines:
        blocks.append(_Block(kind, "\n".join(lines), page.page_index, page.page_index))
    return blocks


def _count_leading_furniture(blocks: Sequence[_Block]) -> int:
    """Count the page's leading short paragraphs that do not end a sentence."""
    for count, block in enumerate(blocks):
        is_furniture = is_page_furniture(block.text) and not ends_sentence(block.text)
        if block.kind != PARAGRAPH or not is_furniture:
            return count
    return len(blocks)


def _classify_line(stripped: str) -> str:
    """Return the block kind a non-blank line belongs to."""
    if stripped.startswith("#"):
        return HEADING
    if stripped.startswith("|"):
        return TABLE
    return PARAGRAPH


def _split_table(text: str, limit: int, counter: TokenCounter) -> list[str]:
    """Split a table by rows, repeating its header and separator rows on every piece."""
    lines = text.split("\n")
    has_separator = len(lines) > 1 and _TABLE_SEPARATOR_ROW.match(lines[1])
    head = lines[:2] if has_separator else lines[:1]
    pieces: list[str] = []
    rows: list[str] = []
    for row in lines[len(head) :]:
        if rows and counter.count("\n".join([*head, *rows, row])) > limit:
            pieces.append("\n".join([*head, *rows]))
            rows = []
        rows.append(row)
    pieces.append("\n".join([*head, *rows]))
    # A single row (or a header) too long for the cap falls back to token cuts.
    return [cut for piece in pieces for cut in _cut_to_limit(piece, limit, counter)]


def _split_paragraph(text: str, limit: int, counter: TokenCounter) -> list[str]:
    """Split text at sentence ends, then by tokens where a sentence alone is too long."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        candidate = f"{current} {sentence}" if current else sentence
        if counter.count(candidate) <= limit:
            current = candidate
            continue
        if current:
            pieces.append(current)
        *full_cuts, current = _cut_to_limit(sentence, limit, counter)
        pieces.extend(full_cuts)
    if current:
        pieces.append(current)
    return pieces


def _cut_to_limit(text: str, limit: int, counter: TokenCounter) -> list[str]:
    """Return the text whole when it fits, else cut it by tokens."""
    return [text] if counter.count(text) <= limit else counter.split(text, limit)
