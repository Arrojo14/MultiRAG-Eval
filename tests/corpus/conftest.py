"""Shared fixtures for the corpus tests."""

import pytest
import tiktoken

from multirag_eval.corpus.tokens import ENCODING_NAME, TokenCounter


@pytest.fixture(scope="session")
def counter() -> TokenCounter:
    """Return the real o200k counter the corpus commands use."""
    return TokenCounter(tiktoken.get_encoding(ENCODING_NAME))
