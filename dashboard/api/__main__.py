"""Serve the dashboard API: `uv run python -m dashboard.api [--port N] [--db PATH]`."""

import argparse
import sys
from pathlib import Path

import tiktoken
import uvicorn

from dashboard.api.app import create_app
from dashboard.api.preparation.sources import PreparationSources
from dashboard.api.read_only_store import ReadOnlyDatabase
from multirag_eval.corpus.build import CorpusPaths
from multirag_eval.corpus.tokens import ENCODING_NAME, TokenCounter

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_DATABASE = REPOSITORY_ROOT / "data" / "benchmark.sqlite"


def main() -> None:
    """Parse the arguments, build the application and serve it until interrupted."""
    parser = argparse.ArgumentParser(description="Serve the read-only dashboard API.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="interface to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port to bind")
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_DATABASE, help="benchmark database, opened read-only"
    )
    arguments = parser.parse_args()
    if not arguments.db.exists():
        sys.exit(f"{arguments.db} does not exist; run the benchmark first")
    paths = CorpusPaths(REPOSITORY_ROOT / "data", REPOSITORY_ROOT / "benchmark")
    sources = PreparationSources(
        corpus=paths,
        lancedb_dir=paths.data_dir / "lancedb",
        tests_dir=REPOSITORY_ROOT / "tests",
    )
    counter = TokenCounter(tiktoken.get_encoding(ENCODING_NAME))
    app = create_app(ReadOnlyDatabase(arguments.db), sources, counter)
    uvicorn.run(app, host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
