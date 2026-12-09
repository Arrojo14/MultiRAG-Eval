"""Tests for how the preparation view names the index directory."""

from pathlib import Path

from dashboard.api.preparation.index_status import display_directory

ROOT = Path("/home/someone/MultiRAG-Eval")


def test_a_directory_in_the_repository_shows_relative_to_it() -> None:
    """The machine's own path never reaches the page."""
    assert display_directory(ROOT / "data" / "lancedb", ROOT) == "data/lancedb"


def test_a_directory_outside_the_repository_shows_only_its_name() -> None:
    """An override outside the repository still hides the parent folders."""
    assert display_directory(Path("/mnt/elsewhere/lancedb"), ROOT) == "lancedb"
