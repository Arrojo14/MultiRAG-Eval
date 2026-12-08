"""Sort chunk boundaries by what they cut, from the chunks and their parsed pages; pure functions.

The chunker closes chunks between page blocks, except at three places: a page break inside a
running paragraph it could not join to its continuation, an oversized paragraph split at sentence
ends or by tokens, and an oversized table split by rows. Each boundary is matched back to its page
text to tell which it is.
"""

from collections.abc import Sequence

from multirag_eval.corpus.chunking import (
    BLOCK_SEPARATOR,
    JOIN_SEPARATOR,
    ends_sentence,
    is_page_furniture,
)
from multirag_eval.schemas import Chunk, ParsedPage

BETWEEN_BLOCKS = "between_blocks"
OPEN_PAGE_BREAK = "open_page_break"
SENTENCE_SPLIT = "sentence_split"
TOKEN_CUT = "token_cut"
TABLE_SPLIT = "table_split"
BOUNDARY_KINDS = (BETWEEN_BLOCKS, OPEN_PAGE_BREAK, SENTENCE_SPLIT, TOKEN_CUT, TABLE_SPLIT)
_HEADING_MARK = "#"
_TABLE_MARK = "|"
_TABLE_HEAD_ROWS = 2


def count_boundaries(chunks: Sequence[Chunk], pages: Sequence[ParsedPage]) -> dict[str, int]:
    """Count one filing's chunk boundaries by what they cut.

    Args:
        chunks: The filing's chunks in order.
        pages: The filing's parsed pages in page order.

    Returns:
        Boundaries per kind in `BOUNDARY_KINDS`; they add up to one less than the chunks.
    """
    counts = dict.fromkeys(BOUNDARY_KINDS, 0)
    for previous, following in zip(chunks, chunks[1:], strict=False):
        counts[classify_boundary(previous, following, pages)] += 1
    return counts


def classify_boundary(previous: Chunk, following: Chunk, pages: Sequence[ParsedPage]) -> str:
    """Tell what the boundary between two neighbouring chunks of a filing cuts.

    A page-break boundary is open when the last paragraph before it, past any trailing page
    furniture, does not end a sentence, by the chunker's own `is_page_furniture` and
    `ends_sentence`.

    Args:
        previous: The chunk before the boundary.
        following: The chunk after it.
        pages: The filing's parsed pages in page order.

    Returns:
        One of `BOUNDARY_KINDS`.
    """
    if following.page_start > previous.page_end:
        return OPEN_PAGE_BREAK if _ends_open(previous.body) else BETWEEN_BLOCKS
    last = previous.body.split(BLOCK_SEPARATOR)[-1]
    first = following.body.split(BLOCK_SEPARATOR)[0]
    text = _page_text(pages, previous.page_end)
    if last + first in text:
        return TOKEN_CUT
    if f"{last} {first}" in text:
        return SENTENCE_SPLIT
    if _continues_table(last, first, text):
        return TABLE_SPLIT
    return BETWEEN_BLOCKS


def sits_at_page_break(previous: Chunk, following: Chunk, pages: Sequence[ParsedPage]) -> bool:
    """Tell whether the boundary between two neighbouring chunks of a filing is a page break.

    The chunker joins a paragraph cut by a page break to its continuation, so a chunk closed at
    that break ends on the page the next chunk starts on. Such a chunk is told apart by its last
    paragraph, past page furniture, appearing in that page only as the tail after a join.

    Args:
        previous: The chunk before the boundary.
        following: The chunk after it.
        pages: The filing's parsed pages in page order.

    Returns:
        True when the following chunk starts on a later page, or right after a joined paragraph.
    """
    if following.page_start != previous.page_end:
        return following.page_start > previous.page_end
    last = _last_paragraph(previous.body)
    text = _page_text(pages, previous.page_end)
    if last is None or last in text:
        return False
    return any(
        last[index + len(JOIN_SEPARATOR) :] in text
        for index in range(len(last))
        if last.startswith(JOIN_SEPARATOR, index)
    )


def _last_paragraph(body: str) -> str | None:
    """Return a chunk's last paragraph past page furniture; None if a heading or table ends it."""
    for block in reversed(body.split(BLOCK_SEPARATOR)):
        stripped = block.lstrip()
        if stripped.startswith((_HEADING_MARK, _TABLE_MARK)):
            return None
        if not is_page_furniture(stripped):
            return block
    return None


def _ends_open(body: str) -> bool:
    """Tell whether a chunk's last paragraph, past page furniture, stops mid-sentence."""
    last = _last_paragraph(body)
    return last is not None and not ends_sentence(last.lstrip())


def _continues_table(last: str, first: str, text: str) -> bool:
    """Tell whether `first` repeats the head of table piece `last` and carries on its rows."""
    if not (last.lstrip().startswith(_TABLE_MARK) and first.lstrip().startswith(_TABLE_MARK)):
        return False
    last_lines, first_lines = last.split("\n"), first.split("\n")
    head_rows = 0
    for last_line, first_line in zip(last_lines[:_TABLE_HEAD_ROWS], first_lines, strict=False):
        if last_line != first_line:
            break
        head_rows += 1
    # A middle piece repeats the head too, so only the rows after it run on in the page.
    last_rows = "\n".join(last_lines[head_rows:])
    first_rows = "\n".join(first_lines[head_rows:])
    return head_rows > 0 and bool(last_rows and first_rows) and f"{last_rows}\n{first_rows}" in text


def _page_text(pages: Sequence[ParsedPage], page_index: int) -> str:
    """Return a page's markdown with trailing spaces removed per line, as the chunker reads it."""
    if not 0 <= page_index < len(pages):
        return ""
    return "\n".join(line.rstrip() for line in pages[page_index].markdown.split("\n"))
