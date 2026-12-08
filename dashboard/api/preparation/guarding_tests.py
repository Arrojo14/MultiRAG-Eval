"""List the tests that guard the corpus and retrieval logic, by reading their source."""

import ast
from pathlib import Path

from dashboard.api.preparation.models import GuardingTest

GUARDING_TEST_FILES = (
    "corpus/test_chunking.py",
    "corpus/test_rendering.py",
    "corpus/test_selection.py",
    "evaluation/test_metrics.py",
    "evaluation/test_judging.py",
)
_TEST_PREFIX = "test_"


def list_guarding_tests(tests_dir: Path) -> list[GuardingTest]:
    """Read the test names and docstring summaries; the tests are not run.

    Args:
        tests_dir: The repository's `tests` directory.

    Returns:
        One entry per test function, in file order; files that do not exist are skipped.
    """
    found = []
    for relative in GUARDING_TEST_FILES:
        path = tests_dir / relative
        if not path.exists():
            continue
        module = ast.parse(path.read_text(encoding="utf-8"))
        found += [
            GuardingTest(
                file=f"tests/{relative}",
                name=node.name,
                summary=(ast.get_docstring(node) or "").split("\n")[0],
            )
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith(_TEST_PREFIX)
        ]
    return found
