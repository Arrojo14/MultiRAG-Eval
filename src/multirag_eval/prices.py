"""Dated price table and the cost of one call per model."""

import math

PRICE_TABLE_DATE = "2026-12-07"
# SubQ's docs page lists Savant as "Free"; costs use the paid rates of https://subq.ai/pricing.
SUBQ_INPUT_USD_PER_TOKEN = 0.10e-6
SUBQ_CACHED_INPUT_USD_PER_TOKEN = 0.01e-6
SUBQ_OUTPUT_USD_PER_TOKEN = 0.50e-6
# Gemini Embedding 2 online text input, https://cloud.google.com/vertex-ai/generative-ai/pricing.
EMBEDDING_INPUT_USD_PER_TOKEN = 0.20e-6
DECISIONS_INPUT_USD_PER_TOKEN = 0.10e-6
VERTEX_USD_PER_QUERY = 1.00 / 1000
# Vertex bills one query per started 100 records of a request.
VERTEX_RECORDS_PER_QUERY = 100


def subq_cost(tokens_in: int, tokens_cached: int, tokens_out: int) -> float:
    """Price one `subq-savant-1.4` call.

    Args:
        tokens_in: Prompt tokens, cached ones included.
        tokens_cached: Prompt tokens served from the cache.
        tokens_out: Completion tokens, reasoning included.

    Returns:
        The cost in USD.
    """
    return (
        (tokens_in - tokens_cached) * SUBQ_INPUT_USD_PER_TOKEN
        + tokens_cached * SUBQ_CACHED_INPUT_USD_PER_TOKEN
        + tokens_out * SUBQ_OUTPUT_USD_PER_TOKEN
    )


def embedding_cost(tokens_in: int) -> float:
    """Price one `gemini-embedding-2` request.

    Args:
        tokens_in: Input tokens of every text in the request.

    Returns:
        The cost in USD.
    """
    return tokens_in * EMBEDDING_INPUT_USD_PER_TOKEN


def decisions_cost(tokens_in: int) -> float:
    """Price one `gemini-decision-1` request.

    Args:
        tokens_in: Billed input tokens of the request.

    Returns:
        The cost in USD.
    """
    return tokens_in * DECISIONS_INPUT_USD_PER_TOKEN


def vertex_cost(records: int) -> float:
    """Price one `semantic-ranker-default-005` request.

    Args:
        records: Records sent in the request.

    Returns:
        The cost in USD.
    """
    return math.ceil(records / VERTEX_RECORDS_PER_QUERY) * VERTEX_USD_PER_QUERY
