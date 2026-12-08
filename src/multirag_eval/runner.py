"""`run`: fix the run scope, check the preparation, answer the pending questions."""

import logging
import time
from collections.abc import Callable, Sequence

from lancedb import DBConnection

from multirag_eval import schemas
from multirag_eval.arms import CANDIDATES, Arms, Models
from multirag_eval.corpus import build, financebench, rendering, selection
from multirag_eval.corpus.build import CorpusPaths
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.model_calls import ANSWER_SYSTEM_PROMPT, AuthError, build_question_message
from multirag_eval.retrieval.lance_index import DEFAULT_SEMANTIC_WEIGHT, open_chunk_index
from multirag_eval.schemas import FULL_CONTEXT, Manifest, Question
from multirag_eval.store import AnswerRecord, CallTag, RunScope, Store

logger = logging.getLogger(__name__)

DEFAULT_SUBQ_RATIO = 1.3
MAX_ERROR_SHARE = 0.2
# SubQ's prefix cache needs time to settle after the warm-up: the 2026-12-07 probe hit 99.9%
# cached 61 s later and nothing at 0.7 s; SubQ documents no readiness delay.
CACHE_SETTLE_SECONDS = 120
# SubQ's default limit for subq-savant-1.4 counts cached tokens and checks each request against
# an estimate of its tokens on arrival; the per-minute windows reset at the start of each minute
# and a 429 carries no Retry-After (https://docs.subq.ai/using-the-api/rate-limits/).
SUBQ_INPUT_TOKENS_PER_MINUTE = 5_000_000
RATE_LIMIT_WINDOW_SECONDS = 60
PACING_MARGIN_SECONDS = 5


def full_context_spacing_seconds(request_tokens: int) -> float:
    """Return the seconds between full-context request starts that stay under SubQ's limit.

    Args:
        request_tokens: Estimated SubQ input tokens of one request, cached tokens included.

    Returns:
        The rate-limit window divided by the requests that fit in it (at least one), plus the
        margin: 65 s for a request of more than half the per-minute limit.
    """
    requests_per_window = max(1, SUBQ_INPUT_TOKENS_PER_MINUTE // request_tokens)
    return RATE_LIMIT_WINDOW_SECONDS / requests_per_window + PACING_MARGIN_SECONDS


def resolve_semantic_weight(
    run_id: str, stored: RunScope | None, semantic_weight: float | None
) -> float:
    """Return a run's fusion weight: the stored one, else the flag's, else the default.

    Args:
        run_id: The run name.
        stored: The run's stored scope; None before its first `run`.
        semantic_weight: `--semantic-weight`, or None when not given.

    Returns:
        The weight the run's hybrid search uses.

    Raises:
        ValueError: If the flag differs from the stored weight.
    """
    if stored is None:
        return DEFAULT_SEMANTIC_WEIGHT if semantic_weight is None else semantic_weight
    if semantic_weight not in (None, stored.semantic_weight):
        raise ValueError(
            f"run {run_id} has semantic weight {stored.semantic_weight}: drop --semantic-weight"
        )
    return stored.semantic_weight


class ArmAborted(Exception):
    """An automatic abort of one arm; its stored answers stay and a rerun resumes."""


class Runner:
    """Run one arm over a run's questions: scope, start checks, resume, warm-up and aborts.

    Args:
        paths: Corpus file locations.
        models: The model requests.
        db: The LanceDB connection holding the chunk table that `prepare` built.
        store: The benchmark database.
        counter: o200k counter for the full-context window guard.
        sleep: Waits the given seconds; the full-context arm waits for the cache to settle and
            between its questions.
    """

    def __init__(
        self,
        paths: CorpusPaths,
        models: Models,
        db: DBConnection,
        store: Store,
        counter: TokenCounter,
        sleep: Callable[[float], None],
    ) -> None:
        self._paths = paths
        self._models = models
        self._db = db
        self._store = store
        self._counter = counter
        self._sleep = sleep

    def run(
        self,
        run_id: str,
        arm: str,
        doc_names: Sequence[str] | None,
        limit: int | None,
        semantic_weight: float | None,
    ) -> None:
        """Answer, one at a time, the run's questions without an answer free of error.

        Full-context questions start at least `full_context_spacing_seconds` apart.

        Args:
            run_id: The run name; its first `run` stores the scope.
            arm: The arm.
            doc_names: `--filings`; None for the stored scope, or all manifest filings at first.
            limit: `--limit`: questions taken round-robin over the filings in the order given.
            semantic_weight: `--semantic-weight`, the vector share of the hybrid fusion; None
                for the stored weight, or `DEFAULT_SEMANTIC_WEIGHT` at first.

        Raises:
            ValueError: If the flags change a stored scope or weight, or the preparation is
                incomplete.
            ArmAborted: On a failed window guard, an uncached first full-context answer or
                failures in this command on more than 20% of the run's questions.
            AuthError: If a provider refuses the credentials.
        """
        manifest = build.read_manifest(self._paths)
        questions = financebench.load_questions(self._paths.raw_file(financebench.QUESTIONS_PATH))
        scope = self._resolve_scope(run_id, manifest, questions, doc_names, limit, semantic_weight)
        errors = self._store.read_answer_errors(run_id, arm)
        by_id = {question.question_id: question for question in questions}
        scoped = [by_id[question_id] for question_id in scope.question_ids]
        done = [q for q in scoped if q.question_id in errors and errors[q.question_id] is None]
        pending = [question for question in scoped if question not in done]
        total = len(scoped)
        logger.info("run %s %s: %d of %d questions pending", run_id, arm, len(pending), total)
        if not pending:
            return
        arms = self._build_arms(run_id, arm, scope, manifest)
        message, spacing = (
            self._warm_up(run_id, scope, by_id, manifest) if arm == FULL_CONTEXT else ("", 0.0)
        )
        answered = failed = 0
        next_start = time.monotonic()
        for question in pending:
            if spacing:
                next_start = self._wait_for_turn(next_start, spacing)
            try:
                answer = arms.answer(arm, question, message, first_after_warm_up=answered == 0)
            except AuthError:
                raise
            except Exception as error:
                failed += 1
                self._store_error(run_id, arm, question, error, failed, total)
                continue
            if arm == FULL_CONTEXT and answered == 0 and answer.tokens_cached == 0:
                raise ArmAborted("the first question after the warm-up hit no cached tokens")
            answered += 1

    def _resolve_scope(
        self,
        run_id: str,
        manifest: Manifest,
        questions: Sequence[Question],
        doc_names: Sequence[str] | None,
        limit: int | None,
        semantic_weight: float | None,
    ) -> RunScope:
        """Return the stored scope, or store a new one; flags that change it are an error."""
        stored = self._store.read_run(run_id)
        weight = resolve_semantic_weight(run_id, stored, semantic_weight)
        if stored is not None and doc_names is None and limit is None:
            return stored
        by_name = {filing.doc_name: filing for filing in manifest.filings}
        given = doc_names or list(by_name)
        if unknown := set(given) - set(by_name):
            raise ValueError(f"not in the manifest: {', '.join(sorted(unknown))}")
        in_scope = [question for question in questions if question.doc_name in given]
        ids = [question.question_id for question in in_scope]
        if limit is not None:
            ids = selection.take_round_robin([by_name[name] for name in given], in_scope, limit)
        scope = RunScope([name for name in by_name if name in given], ids, weight)
        if stored is None:
            self._store.create_run(run_id, scope)
        elif scope != stored:
            raise ValueError(f"run {run_id} has another scope: drop --filings and --limit")
        return scope

    def _build_arms(self, run_id: str, arm: str, scope: RunScope, manifest: Manifest) -> Arms:
        """Check that the run's chunks are prepared, then build the arm flows over them."""
        chunks = {
            chunk.chunk_id: chunk
            for chunk in build.read_manifest_chunks(self._paths, manifest)
            if chunk.doc_name in scope.filings
        }
        embedded = self._store.read_embedded_chunk_ids()
        if unembedded := sum(chunk_id not in embedded for chunk_id in chunks):
            raise ValueError(f"{unembedded} chunks lack an embedding")
        if arm == schemas.HYBRID_DECISIONS and (
            missing := self._count_without_candidates(run_id, scope)
        ):
            raise ValueError(f"{missing} questions lack hybrid_vertex candidates")
        index = open_chunk_index(self._db)
        return Arms(run_id, chunks, index, scope.semantic_weight, self._models, self._store)

    def _count_without_candidates(self, run_id: str, scope: RunScope) -> int:
        """Count the run's questions without `hybrid_vertex` candidates."""
        return sum(
            not self._store.read_retrieval(run_id, schemas.HYBRID_VERTEX, question_id, CANDIDATES)
            for question_id in scope.question_ids
        )

    def _warm_up(
        self, run_id: str, scope: RunScope, questions: dict[str, Question], manifest: Manifest
    ) -> tuple[str, float]:
        """Build the context message, check the window, warm and settle SubQ's cache.

        Returns the message and the seconds between question starts.
        """
        documents = financebench.load_documents(self._paths.raw_file(financebench.DOCUMENTS_PATH))
        filings = [documents[name] for name in scope.filings]
        message = rendering.render_context_message(
            [rendering.render_filing(doc, build.read_pages(self._paths, doc)) for doc in filings]
        )
        count = self._counter.count
        estimate = selection.estimate_window_tokens(
            manifest.subq_ratio or DEFAULT_SUBQ_RATIO,
            count(ANSWER_SYSTEM_PROMPT),
            count(message),
            (count(build_question_message(questions[id_].question)) for id_ in scope.question_ids),
        )
        if estimate > selection.WINDOW_LIMIT_TOKENS:
            raise ArmAborted(
                f"window guard: {estimate} estimated tokens > {selection.WINDOW_LIMIT_TOKENS}"
            )
        warmed = self._store.has_call(run_id, FULL_CONTEXT, schemas.WARM_CACHE)
        phase = schemas.CACHE_REWARM if warmed else schemas.PREPARATION
        tag = CallTag(run_id, FULL_CONTEXT, phase, schemas.WARM_CACHE, None)
        self._models.subq.warm_up(message, tag)
        self._sleep(CACHE_SETTLE_SECONDS)
        spacing = full_context_spacing_seconds(estimate)
        logger.info(
            "full_context: %d tokens per request, questions %.1f s apart", estimate, spacing
        )
        return message, spacing

    def _wait_for_turn(self, next_start: float, spacing: float) -> float:
        """Sleep until `next_start` (monotonic clock); return the next question's earliest start."""
        now = time.monotonic()
        if now < next_start:
            self._sleep(next_start - now)
        return max(now, next_start) + spacing

    def _store_error(
        self,
        run_id: str,
        arm: str,
        question: Question,
        error: Exception,
        failed: int,
        question_count: int,
    ) -> None:
        """Store a failed question's error; abort when `failed` passes 20% of the run's."""
        logger.warning("run %s %s %s failed: %s", run_id, arm, question.question_id, error)
        message = f"{type(error).__name__}: {error}"
        self._store.save_answer(AnswerRecord(run_id, arm, question.question_id, error=message))
        if failed > MAX_ERROR_SHARE * question_count:
            raise ArmAborted(
                f"{failed} of {question_count} answers failed in this command"
            ) from error
