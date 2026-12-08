"""Tests for the arm-3 filing block, the context message and chunk headers."""

from multirag_eval.corpus.financebench import Document
from multirag_eval.corpus.rendering import (
    render_chunk_header,
    render_context_message,
    render_filing,
)
from multirag_eval.schemas import ParsedPage

BOEING = Document(doc_name="BOEING_2022_10K", company="Boeing", doc_type="10k", doc_period=2022)
BESTBUY = Document(
    doc_name="BESTBUY_2024Q2_10Q", company="Best Buy", doc_type="10q", doc_period=2024
)


def _page(index: int, markdown: str) -> ParsedPage:
    """Build a parsed Boeing page."""
    return ParsedPage(doc_name="BOEING_2022_10K", page_index=index, markdown=markdown, tokens=0)


def test_filing_block_numbers_pages_from_one_and_keeps_empty_pages() -> None:
    """Pages are 1-based, trimmed of outer whitespace, and an empty page stays as a page."""
    pages = [_page(0, "## Item 1\n\nBoeing builds planes.\n\n"), _page(1, ""), _page(2, "|a|b|\n")]

    block = render_filing(BOEING, pages)

    assert block == (
        '<filing doc_name="BOEING_2022_10K" company="Boeing" form="10-K" period="2022">\n'
        '<page number="1">\n'
        "## Item 1\n\nBoeing builds planes.\n"
        "</page>\n"
        '<page number="2">\n'
        "</page>\n"
        '<page number="3">\n'
        "|a|b|\n"
        "</page>\n"
        "</filing>"
    )


def test_filing_block_shows_the_quarter_of_a_quarterly_filing() -> None:
    """A 10-Q's period carries the quarter taken from its doc_name."""
    block = render_filing(BESTBUY, [])

    assert block.splitlines()[0] == (
        '<filing doc_name="BESTBUY_2024Q2_10Q" company="Best Buy" form="10-Q" period="2024 Q2">'
    )


def test_context_message_counts_filings_and_separates_them_by_one_blank_line() -> None:
    """The context message opens with the filing count; blocks keep their order."""
    message = render_context_message(["<filing a/>", "<filing b/>"])

    assert message == "The following are 2 company filings.\n\n<filing a/>\n\n<filing b/>"


def test_chunk_header_names_company_form_period_and_section() -> None:
    """The header carries the four metadata fields in a fixed order."""
    header = render_chunk_header(BOEING, "Item 8. Financial Statements and Supplementary Data")

    assert header == (
        "Company: Boeing | Form: 10-K | Period: 2022 | "
        "Section: Item 8. Financial Statements and Supplementary Data"
    )


def test_chunk_header_without_section_leaves_the_section_out() -> None:
    """Before the first heading there is no section to name."""
    assert render_chunk_header(BOEING, "") == "Company: Boeing | Form: 10-K | Period: 2022"
