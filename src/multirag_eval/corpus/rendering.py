"""Render filing blocks (arm-3 format) and chunk headers."""

from collections.abc import Sequence

from multirag_eval import prompts
from multirag_eval.corpus.financebench import Document
from multirag_eval.schemas import ParsedPage

FILING_SEPARATOR = "\n\n"
FULL_CONTEXT_PREAMBLE = prompts.load("full_context_preamble")


def render_filing(document: Document, pages: Sequence[ParsedPage]) -> str:
    """Render one filing as the block arm 3 sends and the manifest budget counts.

    Args:
        document: The filing's metadata.
        pages: Its parsed pages in page order.

    Returns:
        The `<filing>` block with one 1-based `<page>` element per page.
    """
    opening = (
        f'<filing doc_name="{document.doc_name}" company="{document.company}" '
        f'form="{document.form}" period="{document.period}">'
    )
    return "\n".join([opening, *(_render_page(page) for page in pages), "</filing>"])


def render_context_message(filing_blocks: Sequence[str]) -> str:
    """Render the arm-3 context message over filing blocks in manifest order.

    Args:
        filing_blocks: Rendered filing blocks.

    Returns:
        The count line, then the blocks separated by one blank line.
    """
    preamble = FULL_CONTEXT_PREAMBLE.format(n=len(filing_blocks))
    return FILING_SEPARATOR.join([preamble, *filing_blocks])


def render_chunk_header(document: Document, section: str) -> str:
    """Render the metadata line prepended to a chunk's body.

    Args:
        document: The chunk's filing.
        section: The latest heading the chunk holds, else the one in force at its first block;
            empty before any heading.

    Returns:
        `Company | Form | Period | Section`, without the section part when it is empty.
    """
    fields = [
        f"Company: {document.company}",
        f"Form: {document.form}",
        f"Period: {document.period}",
    ]
    if section:
        fields.append(f"Section: {section}")
    return " | ".join(fields)


def _render_page(page: ParsedPage) -> str:
    """Render one page element; an empty page keeps its tags."""
    markdown = page.markdown.strip()
    lines = [f'<page number="{page.page_index + 1}">', markdown, "</page>"]
    return "\n".join(line for line in lines if line)
