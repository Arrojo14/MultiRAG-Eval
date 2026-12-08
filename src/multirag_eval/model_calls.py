"""Every model request, written out in full; each request books exactly one `calls` row.

A failed request is booked `error` with cost 0 and re-raised; a 401 or 403 becomes `AuthError`.
"""

import functools
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import openai
import requests
from google import genai
from google.auth.transport.requests import AuthorizedSession
from google.genai import _interactions, errors, types
from openai import OpenAI

from multirag_eval import prices
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.schemas import (
    MAX_OUTPUT_TOKENS,
    STATUS_BLOCKED,
    STATUS_ERROR,
    STATUS_OK,
    Chunk,
    ScoredChunk,
)
from multirag_eval.store import CallRecord, CallTag, Store

ANSWER_SYSTEM_PROMPT = (
    "You are a financial analyst answering questions about company filings "
    "(10-K, 10-Q, 8-K and earnings releases). "
    "Use only the context provided in this conversation; do not use outside knowledge. "
    "Give the direct answer first, in one to three sentences, with its unit and the period it refers to. "  # noqa: E501
    "When the answer needs a calculation, show the inputs and the result in one short line. "
    "If the context does not contain the information needed to answer, reply exactly: "
    "Cannot be answered from the provided context."
)
EXCERPTS_PREAMBLE = "The following are excerpts from company filings."
WARM_UP_QUESTION = "Reply with the single word READY."
RELEVANCE_KEY = "relevant"
RELEVANCE_INSTRUCTION = (
    'Does this passage contain information needed to answer the question: "{question}"?'
)
SUBQ = "subq"
SUBQ_MODEL = "subq-savant-1.4"
SUBQ_REASONING_EFFORT = "high"
GOOGLE = "google"
LOCAL = "local"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 3072
RANKING_MODEL = "semantic-ranker-default-005"
RANK_URL = (
    "https://discoveryengine.googleapis.com/v1/projects/{project}"
    "/locations/global/rankingConfigs/default_ranking_config:rank"
)
USER_PROJECT_HEADER = "x-goog-user-project"
RANK_TIMEOUT_S = 60
DECISIONS_MODEL = "gemini-decision-1"
NEUTRAL_P_YES = 0.5

_BLOCK_SEPARATOR = "\n\n"
_AUTH_STATUS_CODES = (401, 403)
_BLOCK_MARKERS = ("block", "safety")
# The Decisions client raises the `_interactions` errors, which do not subclass `errors.APIError`.
_DECISIONS_ERRORS = (errors.APIError, _interactions.APIError)


@dataclass(frozen=True)
class Answer:
    """One SubQ answer and its usage.

    Args:
        text: The answer; `""` when SubQ returned no content.
        finish_reason: Why generation stopped (`stop`, `length`, ...).
        tokens_in: Prompt tokens, cached ones included.
        tokens_cached: Prompt tokens served from the cache.
        tokens_out: Completion tokens, reasoning included.
    """

    text: str
    finish_reason: str | None
    tokens_in: int
    tokens_cached: int
    tokens_out: int


class AuthError(Exception):
    """A provider refused the credentials (401 or 403); the whole run must stop."""


def build_question_message(question: str) -> str:
    """Build the question message that closes every answer prompt.

    Args:
        question: The question text.

    Returns:
        `Question: {question}`.
    """
    return f"Question: {question}"


class SubQ:
    """Answer questions with SubQ Savant over excerpts or the full context.

    Args:
        client: OpenAI client at the SubQ base URL, with the SDK's retries.
        store: Books one `calls` row per request.
        counter: o200k counter for the text sent.
    """

    def __init__(self, client: OpenAI, store: Store, counter: TokenCounter) -> None:
        self._client = client
        self._store = store
        self._counter = counter
        # The full context is about 3M tokens: count it once per command, not once per question.
        self._count_context = functools.lru_cache(maxsize=1)(counter.count)

    def answer_from_excerpts(self, question: str, chunks: Sequence[Chunk], tag: CallTag) -> Answer:
        """Answer a question from retrieved chunks.

        Args:
            question: The question text.
            chunks: The context chunks in rank order.
            tag: Where the call is booked.

        Returns:
            The answer and its usage.

        Raises:
            AuthError: If SubQ refuses the key.
            openai.OpenAIError: If the request still fails after the SDK's retries.
        """
        excerpts = _BLOCK_SEPARATOR.join([EXCERPTS_PREAMBLE, *map(render_excerpt, chunks)])
        return self._complete(excerpts, self._counter.count(excerpts), question, tag)

    def answer_from_full_context(self, context_message: str, question: str, tag: CallTag) -> Answer:
        """Answer a question with every filing of the run in context.

        Args:
            context_message: The run's context message (`render_context_message`).
            question: The question text.
            tag: Where the call is booked.

        Returns:
            The answer and its usage; `tokens_cached` tells whether the prefix cache was hit.

        Raises:
            AuthError: If SubQ refuses the key.
            openai.OpenAIError: If the request still fails after the SDK's retries.
        """
        context_tokens = self._count_context(context_message)
        return self._complete(context_message, context_tokens, question, tag)

    def warm_up(self, context_message: str, tag: CallTag) -> Answer:
        """Fill SubQ's prefix cache with the questions' exact model, effort and `max_tokens`.

        Args:
            context_message: The run's context message (`render_context_message`).
            tag: Where the call is booked.

        Returns:
            The warm-up answer and its usage.

        Raises:
            AuthError: If SubQ refuses the key.
            openai.OpenAIError: If the request still fails after the SDK's retries.
        """
        return self.answer_from_full_context(context_message, WARM_UP_QUESTION, tag)

    def _complete(self, context: str, context_tokens: int, question: str, tag: CallTag) -> Answer:
        """Send system prompt, context message and question message; book the call."""
        question_message = build_question_message(question)
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": context},
            {"role": "user", "content": question_message},
        ]
        count = self._counter.count
        o200k_tokens = count(ANSWER_SYSTEM_PROMPT) + context_tokens + count(question_message)
        call = _Call(self._store, tag, SUBQ, SUBQ_MODEL, items=1, o200k_tokens=o200k_tokens)
        answer = call.send(
            lambda: _read_answer(
                self._client.chat.completions.create(
                    model=SUBQ_MODEL,
                    reasoning_effort=SUBQ_REASONING_EFFORT,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    messages=messages,  # pyright: ignore[reportArgumentType]
                )
            )
        )
        tokens = (answer.tokens_in, answer.tokens_cached, answer.tokens_out)
        call.book(STATUS_OK, *tokens, cost_usd=prices.subq_cost(*tokens))
        return answer


class GeminiEmbeddings:
    """Embed chunks and questions with `gemini-embedding-2` on Vertex AI.

    Args:
        client: google-genai Vertex AI client on ADC, billed to the project, with the SDK's retries.
        store: Books one `calls` row per request.
        counter: o200k counter for the text sent, and the token count when Gemini reports none.
    """

    def __init__(self, client: genai.Client, store: Store, counter: TokenCounter) -> None:
        self._client = client
        self._store = store
        self._counter = counter

    def embed_chunks(self, chunks: Sequence[Chunk], tag: CallTag) -> list[list[float]]:
        """Embed chunks in one request; the task goes in the text, not in a parameter.

        Args:
            chunks: The chunks; each is sent as `render_embedding_text` makes it.
            tag: Where the call is booked.

        Returns:
            One 3072-dimension vector per chunk, in order.

        Raises:
            AuthError: If Vertex AI refuses the credentials.
            ValueError: If Gemini returns a different number of vectors than chunks.
            google.genai.errors.APIError: If the request still fails after the SDK's retries.
        """
        return self._embed([render_embedding_text(chunk) for chunk in chunks], tag)

    def embed_query(self, question: str, tag: CallTag) -> list[float]:
        """Embed a question.

        Args:
            question: The question; sent as `task: search result | query: {question}`.
            tag: Where the call is booked.

        Returns:
            The question's 3072-dimension vector.

        Raises:
            AuthError: If Vertex AI refuses the credentials.
            google.genai.errors.APIError: If the request still fails after the SDK's retries.
        """
        return self._embed([f"task: search result | query: {question}"], tag)[0]

    def _embed(self, texts: Sequence[str], tag: CallTag) -> list[list[float]]:
        """Embed each text as its own item and book the call."""
        o200k_tokens = sum(map(self._counter.count, texts))
        call = _Call(self._store, tag, GOOGLE, EMBEDDING_MODEL, len(texts), o200k_tokens)
        response = call.send(lambda: self._request(texts))
        reported = response.usage_metadata.prompt_token_count if response.usage_metadata else None
        tokens_in = reported or o200k_tokens
        call.book(STATUS_OK, tokens_in, cost_usd=prices.embedding_cost(tokens_in))
        return [list(embedding.values or []) for embedding in response.embeddings or []]

    def _request(self, texts: Sequence[str]) -> types.EmbedContentResponse:
        """Send one embedding request and require one vector per text."""
        # A list of plain strings comes back as one aggregated vector; send one Content per text.
        contents = [types.Content(parts=[types.Part(text=text)]) for text in texts]
        response = self._client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONS),
        )
        count = len(response.embeddings or [])
        if count != len(texts):
            raise ValueError(f"sent {len(texts)} texts, got {count} vectors")
        return response


class VertexRanking:
    """Rerank chunks against a question with the Vertex AI Search Ranking API.

    Args:
        session: Session authorised with Application Default Credentials, retrying POSTs.
        project: Google Cloud project that serves and bills the request.
        store: Books one `calls` row per request.
        counter: o200k counter for the text sent.
    """

    def __init__(
        self, session: AuthorizedSession, project: str, store: Store, counter: TokenCounter
    ) -> None:
        self._session = session
        self._project = project
        self._store = store
        self._counter = counter

    def rank(
        self, question: str, chunks: Sequence[Chunk], top_n: int, tag: CallTag
    ) -> list[ScoredChunk]:
        """Rank the chunks and return the best `top_n`.

        Args:
            question: The question text, the ranking query.
            chunks: The candidates; header as record title, body as record content.
            top_n: Number of chunks to return.
            tag: Where the call is booked.

        Returns:
            The best chunks with their scores, sorted by `(-score, chunk_id)`.

        Raises:
            AuthError: On 401, or 403 when the account lacks a Discovery Engine role.
            requests.RequestException: If the request still fails after the session's retries.
        """
        body = {
            "model": RANKING_MODEL,
            "query": question,
            "topN": top_n,
            "ignoreRecordDetailsInResponse": True,
            "records": [
                {"id": chunk.chunk_id, "title": chunk.header, "content": chunk.body}
                for chunk in chunks
            ],
        }
        texts = [question, *(text for chunk in chunks for text in (chunk.header, chunk.body))]
        o200k_tokens = sum(map(self._counter.count, texts))
        call = _Call(self._store, tag, GOOGLE, RANKING_MODEL, len(chunks), o200k_tokens)
        records = call.send(lambda: self._post(body))
        call.book(STATUS_OK, cost_usd=prices.vertex_cost(len(chunks)))
        ranked = [ScoredChunk(record["id"], record["score"]) for record in records]
        return sorted(ranked, key=lambda chunk: (-chunk.score, chunk.chunk_id))

    def _post(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Send one rank request and return its records."""
        response = self._session.post(
            RANK_URL.format(project=self._project),
            json=body,
            headers={USER_PROJECT_HEADER: self._project},
            timeout=RANK_TIMEOUT_S,
        )
        response.raise_for_status()
        return response.json()["records"]


class Decisions:
    """Ask `gemini-decision-1` calibrated questions about a text.

    A `noul` answer is read as P(yes) (`confidence` is max(p, 1 - p) and never used). A blocked
    input (block reason set, or an error naming a block or safety) is booked `blocked` and
    answered neutrally: P(yes) 0.5.

    Args:
        client: google-genai client on the v1beta API; the SDK retries on its own.
        store: Books one `calls` row per request.
        counter: o200k counter for the text sent.
    """

    def __init__(self, client: genai.Client, store: Store, counter: TokenCounter) -> None:
        self._client = client
        self._store = store
        self._counter = counter

    def relevance(self, question: str, chunk: Chunk, tag: CallTag) -> float:
        """Ask whether a chunk holds what a question needs.

        Args:
            question: The question text, quoted in the instruction.
            chunk: The candidate; its text is the input.
            tag: Where the call is booked.

        Returns:
            P(yes), or 0.5 when blocked.

        Raises:
            AuthError: If Gemini refuses the key.
            google.genai._interactions.APIError: If the request fails for another reason.
        """
        instructions = RELEVANCE_INSTRUCTION.format(question=question)
        questions = {RELEVANCE_KEY: {"type": "noul", "instructions": instructions}}
        answers = self._decide(chunk.text, questions, tag)
        return NEUTRAL_P_YES if answers is None else answers[RELEVANCE_KEY].noul

    def _decide(
        self, text: str, questions: dict[str, dict[str, Any]], tag: CallTag
    ) -> dict[str, Any] | None:
        """Send one Decisions request and book it; return the answers, or None when blocked."""
        o200k_tokens = self._counter.count(text) + self._counter.count(json.dumps(questions))
        call = _Call(self._store, tag, GOOGLE, DECISIONS_MODEL, 1, o200k_tokens)
        response = call.send(lambda: self._create(text, questions))
        usage = response.usage if response else None
        tokens_in = (usage.total_input_tokens if usage else None) or 0
        feedback = response.prompt_feedback if response else None
        blocked = response is None or bool(feedback and feedback.block_reason)
        status = STATUS_BLOCKED if blocked else STATUS_OK
        call.book(status, tokens_in, cost_usd=prices.decisions_cost(tokens_in))
        return None if blocked else response.answers

    def _create(self, text: str, questions: dict[str, dict[str, Any]]) -> Any:
        """Send the request; return None when an error says the input was blocked."""
        try:
            return self._client.decisions.create(
                model=DECISIONS_MODEL, input=text, questions=questions
            )
        except _DECISIONS_ERRORS as error:
            # A disabled key answers 403 "... are blocked": a refused key wins over a block.
            if _is_auth_error(error) or not _is_block_error(error):
                raise
            return None


@dataclass
class _Call:
    """One request's `calls` row: booked `error` as soon as the request fails, else by `book`."""

    store: Store
    tag: CallTag
    provider: str
    model: str
    items: int
    o200k_tokens: int | None
    duration_ms: float = 0.0

    def send[T](self, request: Callable[[], T]) -> T:
        """Run and time the request; on failure book an `error` row and re-raise."""
        started = time.perf_counter()
        try:
            response = request()
        except Exception as error:
            self.duration_ms = (time.perf_counter() - started) * 1000
            self.book(STATUS_ERROR, error=f"{type(error).__name__}: {error}")
            if _is_auth_error(error):
                raise AuthError(f"{self.provider} refused the credentials") from error
            raise
        self.duration_ms = (time.perf_counter() - started) * 1000
        return response

    def book(
        self,
        status: str,
        tokens_in: int | None = None,
        tokens_cached: int | None = None,
        tokens_out: int | None = None,
        *,
        cost_usd: float = 0.0,
        error: str | None = None,
    ) -> None:
        """Write the request's one `calls` row."""
        record = CallRecord(
            **asdict(self.tag),
            provider=self.provider,
            model=self.model,
            items=self.items,
            tokens_in=tokens_in,
            tokens_cached=tokens_cached,
            tokens_out=tokens_out,
            o200k_tokens=self.o200k_tokens,
            cost_usd=cost_usd,
            duration_ms=self.duration_ms,
            status=status,
            error=error,
        )
        self.store.record_call(record)


def run_local_stage[T](store: Store, tag: CallTag, model: str, work: Callable[[], T]) -> T:
    """Run a local stage and book its `calls` row: provider `local`, cost 0.

    Args:
        store: Books the row.
        tag: Where the call is booked.
        model: The local engine, `lancedb`.
        work: The stage; its result is returned.

    Returns:
        What `work` returned.
    """
    call = _Call(store, tag, LOCAL, model, items=1, o200k_tokens=None)
    result = call.send(work)
    call.book(STATUS_OK)
    return result


def render_embedding_text(chunk: Chunk) -> str:
    """Render the text Gemini embeds for a chunk: `title: {header} | text: {body}`."""
    return f"title: {chunk.header} | text: {chunk.body}"


def render_excerpt(chunk: Chunk) -> str:
    """Render one chunk as the `<excerpt>` block SubQ receives, with 1-based pages.

    Args:
        chunk: The chunk.

    Returns:
        The block; the `pages` attribute holds one number for a one-page chunk.
    """
    first, last = chunk.page_start + 1, chunk.page_end + 1
    pages = str(first) if first == last else f"{first}-{last}"
    opening = (
        f'<excerpt doc_name="{chunk.doc_name}" company="{chunk.company}" '
        f'form="{chunk.form}" period="{chunk.period}" pages="{pages}">'
    )
    return "\n".join([opening, chunk.text, "</excerpt>"])


def _is_auth_error(error: Exception) -> bool:
    """Tell whether a provider refused the credentials (401 or 403)."""
    if isinstance(error, requests.HTTPError):
        return error.response is not None and error.response.status_code in _AUTH_STATUS_CODES
    if isinstance(error, errors.ClientError):
        return error.code in _AUTH_STATUS_CODES
    return isinstance(
        error,
        openai.AuthenticationError
        | openai.PermissionDeniedError
        | _interactions.AuthenticationError
        | _interactions.PermissionDeniedError,
    )


def _is_block_error(error: Exception) -> bool:
    """Tell whether a Decisions error names a block or the safety filter."""
    message = str(error).lower()
    return any(marker in message for marker in _BLOCK_MARKERS)


def _read_answer(response: Any) -> Answer:
    """Read the first choice and the usage, where any usage field may be None."""
    choice = response.choices[0]
    usage = response.usage
    details = getattr(usage, "prompt_tokens_details", None)
    # A `length` finish may come with no content.
    return Answer(
        text=choice.message.content or "",
        finish_reason=choice.finish_reason,
        tokens_in=getattr(usage, "prompt_tokens", None) or 0,
        tokens_cached=getattr(details, "cached_tokens", None) or 0,
        tokens_out=getattr(usage, "completion_tokens", None) or 0,
    )
