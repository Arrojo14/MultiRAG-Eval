"""Locations of the files the preparation view reads."""

from dataclasses import dataclass
from pathlib import Path

from multirag_eval.corpus.build import CorpusPaths


@dataclass(frozen=True)
class PreparationSources:
    """Where the preparation view finds its files; nothing here is written.

    Args:
        corpus: Corpus file locations (parsed pages, chunks, manifest, raw FinanceBench).
        lancedb_dir: The LanceDB directory; absent until `prepare` runs.
        tests_dir: The test suite, read (never run) to list the pure-logic tests.
    """

    corpus: CorpusPaths
    lancedb_dir: Path
    tests_dir: Path
