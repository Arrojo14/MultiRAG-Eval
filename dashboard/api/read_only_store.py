"""Read-only access to `data/benchmark.sqlite` for the dashboard API."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

from multirag_eval.store import Store


class ReadOnlyDatabase:
    """The benchmark database, opened with `mode=ro` so no statement can write to it.

    Args:
        path: The `benchmark.sqlite` file.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def store(self) -> Iterator[Store]:
        """Open a read-only connection for one request and close it afterwards.

        Yields:
            A store whose reads work and whose writes raise `sqlite3.OperationalError`.
        """
        # FastAPI opens and closes a generator dependency on different worker threads.
        connection = sqlite3.connect(
            f"file:{self._path}?mode=ro", uri=True, check_same_thread=False
        )
        try:
            yield Store(connection)
        finally:
            connection.close()
