"""Tests for the structure-aware chunker."""

from multirag_eval.corpus.chunking import (
    BREAK_MIN_TOKENS,
    HARD_CAP_TOKENS,
    MIN_TOKENS,
    chunk_filing,
)
from multirag_eval.corpus.financebench import Document
from multirag_eval.schemas import ParsedPage

BOEING = Document(doc_name="BOEING_2022_10K", company="Boeing", doc_type="10k", doc_period=2022)


def _pages(*markdowns: str) -> list[ParsedPage]:
    """Build consecutive Boeing pages from markdown strings."""
    return [
        ParsedPage(doc_name=BOEING.doc_name, page_index=index, markdown=markdown, tokens=0)
        for index, markdown in enumerate(markdowns)
    ]


def _sentences(count: int, topic: str = "revenue") -> str:
    """Return a paragraph of `count` short sentences, about 9 tokens each."""
    return " ".join(f"Sentence {index} explains the {topic} trend." for index in range(count))


def test_a_small_page_becomes_one_chunk_with_header_and_section(counter) -> None:
    """One heading and one paragraph fit in a single chunk headed by that section."""
    pages = _pages("## **Item 7. Management's Discussion**\n\nRevenue grew 7% in 2022.\n")

    chunks = chunk_filing(pages, BOEING, counter)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "BOEING_2022_10K#0000"
    assert chunk.section == "Item 7. Management's Discussion"
    assert chunk.header == (
        "Company: Boeing | Form: 10-K | Period: 2022 | Section: Item 7. Management's Discussion"
    )
    assert chunk.body == "## **Item 7. Management's Discussion**\n\nRevenue grew 7% in 2022."
    assert chunk.text == f"{chunk.header}\n{chunk.body}"
    assert chunk.tokens == counter.count(chunk.text)
    assert (chunk.page_start, chunk.page_end) == (0, 0)
    assert (chunk.company, chunk.form, chunk.period) == ("Boeing", "10-K", "2022")


def _table(rows: int) -> str:
    """Return a pipe table with a header row, a separator row and `rows` data rows."""
    lines = ["|Line item|2022|2021|", "|---|---|---|"]
    lines += [
        f"|Segment {index} operating earnings|{index},120|{index},075|" for index in range(rows)
    ]
    return "\n".join(lines)


def test_a_table_under_the_cap_is_never_split(counter) -> None:
    """A table that fits the cap lands whole in one chunk, even past the target size."""
    table = _table(40)
    assert 600 < counter.count(table) < 900
    pages = _pages(f"## Item 8\n\n{_sentences(20)}\n\n{table}\n\n{_sentences(20)}")

    chunks = chunk_filing(pages, BOEING, counter)

    assert sum(table in chunk.body for chunk in chunks) == 1


def test_an_oversized_table_is_split_by_rows_repeating_its_header_rows(counter) -> None:
    """Every piece of a table over the cap starts with the header and separator rows."""
    table = _table(150)
    assert counter.count(table) > HARD_CAP_TOKENS
    header_rows = "|Line item|2022|2021|\n|---|---|---|"

    chunks = chunk_filing(_pages(f"## Item 8\n\n{table}"), BOEING, counter)

    table_chunks = [chunk for chunk in chunks if "|Segment" in chunk.body]
    assert len(table_chunks) >= 3
    for chunk in table_chunks:
        assert chunk.tokens <= HARD_CAP_TOKENS
        table_part = chunk.body[chunk.body.index("|Line item") :]
        assert table_part.startswith(header_rows)
    rows = [
        line
        for chunk in table_chunks
        for line in chunk.body.splitlines()
        if line.startswith("|Segment")
    ]
    assert rows == table.splitlines()[2:]


def test_a_heading_starts_a_new_chunk_only_after_break_min_tokens(counter) -> None:
    """A heading joins a chunk under 560 tokens, even past 200; past 560 it opens a new chunk."""
    medium = _pages(f"## Item 1\n\n{_sentences(40)}\n\n## Item 1A\n\n{_sentences(3)}")
    long = _pages(f"## Item 1\n\n{_sentences(70)}\n\n## Item 1A\n\n{_sentences(3)}")

    medium_chunks = chunk_filing(medium, BOEING, counter)
    long_chunks = chunk_filing(long, BOEING, counter)

    assert len(medium_chunks) == 1
    assert MIN_TOKENS < counter.count(f"## Item 1\n\n{_sentences(40)}") < BREAK_MIN_TOKENS
    assert [chunk.section for chunk in long_chunks] == ["Item 1", "Item 1A"]
    assert long_chunks[0].tokens >= BREAK_MIN_TOKENS
    assert long_chunks[1].body.startswith("## Item 1A")


def test_a_page_boundary_starts_a_new_chunk_only_after_break_min_tokens(counter) -> None:
    """Pages share a chunk until it has 560 tokens; a page that long ends its chunk."""
    medium = _pages(_sentences(40), _sentences(3, "margin"))
    long = _pages(_sentences(70), _sentences(3, "margin"))

    medium_chunks = chunk_filing(medium, BOEING, counter)
    long_chunks = chunk_filing(long, BOEING, counter)

    assert [(chunk.page_start, chunk.page_end) for chunk in medium_chunks] == [(0, 1)]
    assert [(chunk.page_start, chunk.page_end) for chunk in long_chunks] == [(0, 0), (1, 1)]


def test_the_header_names_the_latest_heading_in_the_chunk(counter) -> None:
    """A chunk holding two headings is labelled with the second, not the one it opened under."""
    pages = _pages(f"## Item 7\n\n{_sentences(3)}\n\n## Item 7A\n\n{_sentences(3)}")

    chunks = chunk_filing(pages, BOEING, counter)

    assert len(chunks) == 1
    assert chunks[0].section == "Item 7A"
    assert chunks[0].header.endswith("| Section: Item 7A")
    assert chunks[0].tokens == counter.count(chunks[0].text)


def test_a_sentence_cut_by_a_page_break_is_joined_with_furniture_after_it(counter) -> None:
    """The cut sentence reads whole; the page number and running header follow it, once each."""
    pages = _pages(
        "Repurchases have no time limit. Any shares acquired will be available\n\n32",
        "<u>Table of Contents</u>\n\nfor general corporate purposes.\n\nCash stayed strong.",
    )

    chunks = chunk_filing(pages, BOEING, counter)

    assert len(chunks) == 1
    assert chunks[0].body == (
        "Repurchases have no time limit. Any shares acquired will be available for general "
        "corporate purposes.\n\n32\n\n<u>Table of Contents</u>\n\nCash stayed strong."
    )
    assert (chunks[0].page_start, chunks[0].page_end) == (0, 1)


def test_a_joined_sentence_ends_a_long_chunk_at_the_page_break(counter) -> None:
    """Past 560 tokens the chunk takes the continuation, then closes; the next page goes on."""
    pages = _pages(
        f"{_sentences(70)} Any shares acquired will be available\n\n32",
        f"for general corporate purposes.\n\n{_sentences(3, 'cash')}",
    )

    chunks = chunk_filing(pages, BOEING, counter)

    assert len(chunks) == 2
    assert chunks[0].body.endswith("will be available for general corporate purposes.\n\n32")
    assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [(0, 1), (1, 1)]
    assert chunks[1].body == _sentences(3, "cash")


def test_a_cut_sentence_is_not_joined_past_the_hard_cap(counter) -> None:
    """When the continuation would pass 960 tokens, the chunk closes at the page break as before."""
    continuation = f"for general corporate purposes. {_sentences(50, 'cash')}"
    pages = _pages(f"{_sentences(70)} Any shares acquired will be available\n\n32", continuation)

    chunks = chunk_filing(pages, BOEING, counter)

    assert chunks[0].tokens + counter.count(continuation) > HARD_CAP_TOKENS
    assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [(0, 0), (1, 1)]
    assert chunks[0].body.endswith("will be available\n\n32")
    assert chunks[1].body == continuation


def test_a_page_break_never_joins_a_table(counter) -> None:
    """A table continuing a table, or following a cut sentence, stays its own block."""
    first, second = "|a|b|\n|---|---|\n|1|2|", "|a|b|\n|---|---|\n|3|4|"

    tables = chunk_filing(_pages(first, second), BOEING, counter)
    after_text = chunk_filing(_pages("Shares will be available", second), BOEING, counter)

    assert tables[0].body == f"{first}\n\n{second}"
    assert after_text[0].body == f"Shares will be available\n\n{second}"


def test_the_section_carries_across_pages_until_the_next_heading(counter) -> None:
    """A chunk on a later page keeps the last heading seen, even from an earlier page."""
    pages = _pages(f"# Item 7\n\n{_sentences(70)}", _sentences(30, "cash"))

    chunks = chunk_filing(pages, BOEING, counter)

    assert [chunk.section for chunk in chunks] == ["Item 7", "Item 7"]
    assert chunks[1].header.endswith("| Section: Item 7")


def _messy_filing() -> list[ParsedPage]:
    """Build a filing mixing every block kind, an empty page and oversized blocks."""
    unbroken = " ".join(f"token{index}" for index in range(2500))
    long_heading = "## " + "Very long heading text " * 20
    return _pages(
        f"# PART I\n\n## Item 1. Business\n\n{_sentences(50)}\n\n{_table(30)}",
        "",
        f"{_sentences(5)}\n\n{_table(200)}\n\n{_sentences(250, 'liquidity')}",
        f"{long_heading}\n\n{unbroken}\n|tail|1|\n\n{_sentences(10)}",
        f"## Item 8\n\n{_table(12)}\n\n### Note 1\n\n{_sentences(80, 'tax')}",
    )


def test_every_chunk_stays_within_the_hard_cap(counter) -> None:
    """Whatever the blocks, every chunk's text counts at most 960 o200k tokens."""
    chunks = chunk_filing(_messy_filing(), BOEING, counter)

    assert len(chunks) > 10
    for chunk in chunks:
        assert chunk.tokens == counter.count(chunk.text)
        assert chunk.tokens <= HARD_CAP_TOKENS
        assert len(chunk.section) <= 120


def test_oversized_paragraphs_keep_all_their_text(counter) -> None:
    """Sentence and token splits drop no words of an oversized paragraph."""
    unbroken = " ".join(f"token{index}" for index in range(2500))

    chunks = chunk_filing(_pages(unbroken), BOEING, counter)

    assert len(chunks) > 1
    assert "".join(chunk.body for chunk in chunks) == unbroken


def test_page_spans_are_valid_and_ordinals_consecutive(counter) -> None:
    """Spans lie inside the filing, never run backwards, and ids follow the ordinals."""
    pages = _messy_filing()

    chunks = chunk_filing(pages, BOEING, counter)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.chunk_id for chunk in chunks][:2] == [
        "BOEING_2022_10K#0000",
        "BOEING_2022_10K#0001",
    ]
    previous_end = 0
    for chunk in chunks:
        assert 0 <= chunk.page_start <= chunk.page_end < len(pages)
        assert chunk.page_start >= previous_end
        previous_end = chunk.page_end


def test_chunking_is_deterministic(counter) -> None:
    """Chunking the same pages twice gives byte-identical records."""
    first = [chunk.model_dump_json() for chunk in chunk_filing(_messy_filing(), BOEING, counter)]
    second = [chunk.model_dump_json() for chunk in chunk_filing(_messy_filing(), BOEING, counter)]

    assert first == second
