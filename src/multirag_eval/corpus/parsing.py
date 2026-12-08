"""Parse a PDF into per-page markdown."""

from pathlib import Path

import pymupdf4llm


def parse_pdf(path: Path) -> list[str]:
    """Convert every page of a PDF to markdown with pymupdf4llm.

    Args:
        path: The PDF file.

    Returns:
        One markdown string per PDF page, in page order; empty pages give an empty string.

    Raises:
        ValueError: If pymupdf4llm does not return exactly one result per page.
    """
    page_chunks = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    page_count = page_chunks[0]["metadata"]["page_count"] if page_chunks else 0
    by_number = {chunk["metadata"]["page_number"]: chunk["text"] for chunk in page_chunks}
    if sorted(by_number) != list(range(1, page_count + 1)):
        raise ValueError(f"{path.name}: expected one markdown result per page")
    return [by_number[number] for number in range(1, page_count + 1)]
