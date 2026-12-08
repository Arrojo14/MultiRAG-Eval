"""Trace chunk text back to the parsed page it came from; pure functions.

The chunker does not record which page each block came from, so the views rebuild it: every
block of a chunk body is looked up in the page text, in order, from where the previous one ended.
A paragraph joined across a page break is found as its head on one page and its tail on the next;
the page furniture the chunker moved after it is found afterwards in the text left over.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from multirag_eval.corpus.chunking import (
    BLOCK_SEPARATOR,
    JOIN_SEPARATOR,
    ends_sentence,
    is_page_furniture,
)
from multirag_eval.schemas import Chunk

_TABLE_SEPARATOR_ROW = re.compile(r"^\|[\s:|-]*-[\s:|-]*\|?$")
_TABLE_HEAD_ROWS = 2
_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE_END = "."
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Segment:
    """A run of page text that one chunk holds.

    Args:
        start: First character, inclusive.
        end: Last character, exclusive.
        chunk_id: The chunk holding it.
    """

    start: int
    end: int
    chunk_id: str


@dataclass(frozen=True)
class PageTrace:
    """A page's text and the chunk segments found in it.

    Args:
        text: The page markdown with trailing spaces removed from every line, as the chunker
            reads it.
        segments: Segments in page order; they never overlap.
    """

    text: str
    segments: list[Segment]

    @property
    def characters(self) -> int:
        """Return the page's non-blank characters."""
        return _count_visible(self.text)

    @property
    def traced_characters(self) -> int:
        """Return the non-blank characters that lie in a segment."""
        return sum(_count_visible(self.text[s.start : s.end]) for s in self.segments)

    def is_complete(self) -> bool:
        """Tell whether every non-blank character of the page lies in a segment."""
        return self.traced_characters == self.characters


def trace_page(markdown: str, chunks: Sequence[Chunk]) -> PageTrace:
    """Find, in order, the blocks of the chunks whose page span includes this page.

    Args:
        markdown: The parsed page markdown.
        chunks: The chunks whose span includes the page, in chunk order.

    Returns:
        The normalised page text and one segment per block found on it; blocks that belong to
        a neighbouring page are not found and are skipped.
    """
    text = "\n".join(line.rstrip() for line in markdown.split("\n"))
    cursor = 0
    segments = []
    skipped = []
    for chunk in chunks:
        for block in chunk.body.split(BLOCK_SEPARATOR):
            found = _locate(text, block, cursor) or _locate_joined_part(text, block, cursor)
            if found is None:
                skipped.append((block, chunk.chunk_id))
                continue
            segments.append(Segment(found[0], found[1], chunk.chunk_id))
            cursor = found[1]
    for block, chunk_id in skipped:
        found = _locate_moved_furniture(text, block, segments)
        if found is not None:
            segments.append(Segment(found[0], found[1], chunk_id))
    return PageTrace(text, sorted(segments, key=lambda segment: segment.start))


def evidence_word_share(evidence_text: str, body: str) -> float:
    """Return the share of the evidence's distinct words that appear in a chunk body.

    Args:
        evidence_text: FinanceBench evidence text, extracted by FinanceBench's own tool.
        body: The chunk body.

    Returns:
        A share from 0 to 1; 0 for an evidence text without words.
    """
    words = set(_WORD.findall(evidence_text.lower()))
    if not words:
        return 0.0
    return len(words & set(_WORD.findall(body.lower()))) / len(words)


def count_repeated_table_heads(chunks: Sequence[Chunk]) -> int:
    """Count chunks that open with the header rows the previous chunk's last table had.

    The chunker repeats a split table's header and separator rows on every piece; that is the
    only text it ever copies into two chunks.

    Args:
        chunks: One filing's chunks in order.

    Returns:
        How many chunks start with a repeated table head.
    """
    return sum(
        _table_head(_first_block(current)) is not None
        and _table_head(_first_block(current)) == _table_head(_last_table(previous))
        for previous, current in zip(chunks, chunks[1:], strict=False)
    )


def _locate(text: str, block: str, cursor: int) -> tuple[int, int] | None:
    """Find a block right after the cursor, with only blank text between them."""
    for candidate in _block_variants(block):
        start = text.find(candidate, cursor)
        while start >= 0 and not text[cursor:start].strip():
            end = start + len(candidate)
            if _starts_cleanly(text, start) and _ends_cleanly(text, end, candidate):
                return start, end
            start = text.find(candidate, start + 1)
    return None


def _locate_joined_part(text: str, block: str, cursor: int) -> tuple[int, int] | None:
    """Find a page's part of a paragraph joined across page breaks, after the cursor.

    The part opens the block, closes it, or sits inside it when the paragraph runs over three
    pages or more. Leading page furniture before the part is skipped.
    """
    for start, end in _paragraphs_after(text, cursor):
        paragraph = text[start:end]
        if is_page_furniture(paragraph) and not ends_sentence(paragraph):
            continue
        is_part = (
            block.startswith(f"{paragraph}{JOIN_SEPARATOR}")
            or block.endswith(f"{JOIN_SEPARATOR}{paragraph}")
            or f"{JOIN_SEPARATOR}{paragraph}{JOIN_SEPARATOR}" in block
        )
        return (start, end) if is_part else None
    return None


def _locate_moved_furniture(
    text: str, block: str, segments: Sequence[Segment]
) -> tuple[int, int] | None:
    """Find a furniture block, moved after a joined paragraph, as whole lines no segment holds."""
    if not is_page_furniture(block):
        return None
    start = text.find(block)
    while start >= 0:
        end = start + len(block)
        whole_lines = (start == 0 or text[start - 1] == "\n") and (
            end == len(text) or text[end] == "\n"
        )
        if whole_lines and not any(s.start < end and start < s.end for s in segments):
            return start, end
        start = text.find(block, start + 1)
    return None


def _paragraphs_after(text: str, cursor: int) -> Iterator[tuple[int, int]]:
    """Yield the spans of the blank-line separated paragraphs from the cursor on."""
    start = _block_start(text, cursor)
    for separator in _PARAGRAPH_BREAK.finditer(text, start):
        if text[start : separator.start()].strip():
            yield start, separator.start()
        start = separator.end()
    if text[start:].strip():
        yield start, len(text.rstrip())


def _block_start(text: str, cursor: int) -> int:
    """Skip the newlines, or the space of a sentence split, between the cursor and a block."""
    rest = text[cursor:]
    if rest.startswith(" ") and cursor and text[cursor - 1] != "\n":
        return cursor + 1
    return cursor + len(rest) - len(rest.lstrip("\n"))


def _block_variants(block: str) -> Iterator[str]:
    """Yield the block, then a split-table piece without its repeated header rows."""
    yield block
    lines = block.split("\n")
    if len(lines) > _TABLE_HEAD_ROWS and _table_head(block) is not None:
        yield "\n".join(lines[_TABLE_HEAD_ROWS:])


def _starts_cleanly(text: str, start: int) -> bool:
    """Tell whether a match starts a line or follows a sentence split's space."""
    return start == 0 or text[start - 1] in "\n "


def _ends_cleanly(text: str, end: int, candidate: str) -> bool:
    """Tell whether a match ends a line, or ends a sentence that a split cut at its space."""
    if end == len(text) or text[end] == "\n":
        return True
    return text[end] == " " and candidate.endswith(_SENTENCE_END)


def _table_head(block: str | None) -> str | None:
    """Return a table block's header and separator rows, None for any other block."""
    if block is None:
        return None
    lines = block.split("\n")
    if len(lines) < _TABLE_HEAD_ROWS or not _TABLE_SEPARATOR_ROW.match(lines[1]):
        return None
    return "\n".join(lines[:_TABLE_HEAD_ROWS])


def _first_block(chunk: Chunk) -> str:
    """Return a chunk's first block."""
    return chunk.body.split(BLOCK_SEPARATOR)[0]


def _last_table(chunk: Chunk) -> str | None:
    """Return a chunk's last block when it is a table, else None."""
    last = chunk.body.split(BLOCK_SEPARATOR)[-1]
    return last if _table_head(last) is not None else None


def _count_visible(text: str) -> int:
    """Count the non-blank characters of a text."""
    return sum(not character.isspace() for character in text)
