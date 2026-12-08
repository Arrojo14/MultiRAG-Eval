"""The arm flows: answer one question and store its retrievals and answer."""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from multirag_eval import model_calls, schemas
from multirag_eval.evaluation.metrics import PageSpan, chunk_covers_gold
from multirag_eval.retrieval.lance_index import ChunkIndex
from multirag_eval.schemas import Chunk, Question, ScoredChunk
from multirag_eval.store import AnswerRecord, CallTag, Store

CANDIDATES = "candidates"
CONTEXT = "context"
CANDIDATE_COUNT = 10
CONTEXT_COUNT = 5
VERTEX_ARMS = (schemas.HYBRID_VERTEX,)
REWARM_CACHED_SHARE = 0.5
RELEVANCE_WORKERS = 8

_LANCEDB = "lancedb"


@dataclass(frozen=True)
class Models:
    """The model requests an arm may send.

    Args:
        subq: Answers from excerpts or the full context.
        embeddings: Embeds the question (`hybrid_vertex`).
        ranking: Reranks candidates with Vertex; only the `VERTEX_ARMS` need it, else None.
        decisions: Rates relevance (`hybrid_decisions`).
    """

    subq: model_calls.SubQ
    embeddings: model_calls.GeminiEmbeddings
    ranking: model_calls.VertexRanking | None
    decisions: model_calls.Decisions


class Arms:
    """Answer the questions of one run; every stage is stored as soon as it completes.

    Args:
        run_id: The run.
        chunks: The run's chunks by chunk_id; LanceDB searches are restricted to their filings.
        index: The LanceDB chunk table.
        semantic_weight: The run's vector share of the hybrid fusion.
        models: The model requests.
        store: Holds the calls, retrievals and answers.
    """

    def __init__(
        self,
        run_id: str,
        chunks: dict[str, Chunk],
        index: ChunkIndex,
        semantic_weight: float,
        models: Models,
        store: Store,
    ) -> None:
        self._run_id = run_id
        self._filings = sorted({chunk.doc_name for chunk in chunks.values()})
        self._chunks = chunks
        self._index = index
        self._semantic_weight = semantic_weight
        self._models = models
        self._store = store

    def answer(
        self,
        arm: str,
        question: Question,
        context_message: str = "",
        first_after_warm_up: bool = False,
    ) -> model_calls.Answer:
        """Answer one question with one arm and store its retrievals and answer.

        `e2e_ms` runs from the first stage to the stored answer.

        Args:
            arm: The arm.
            question: The golden question.
            context_message: The run's context message; `full_context` only.
            first_after_warm_up: Whether this is the first question call after the warm-up, which
                is never a re-warm whatever it cached; `full_context` only.

        Returns:
            The stored answer; for `full_context`, `tokens_cached` tells whether the cache hit.

        Raises:
            AuthError: If a provider refuses the credentials.
            Exception: The first stage that still fails after the SDK's retries.
        """
        started = time.perf_counter()
        if arm == schemas.FULL_CONTEXT:
            return self._answer_full_context(
                question, context_message, started, first_after_warm_up
            )
        retrievers: dict[str, Callable[[Question], list[ScoredChunk]]] = {
            schemas.HYBRID_VERTEX: self._retrieve_hybrid_vertex,
            schemas.HYBRID_DECISIONS: self._retrieve_hybrid_decisions,
        }
        retrieved = retrievers[arm](question)
        answer = self._models.subq.answer_from_excerpts(
            question.question,
            [self._chunks[chunk.chunk_id] for chunk in retrieved[:CONTEXT_COUNT]],
            self._tag(arm, schemas.SUBQ_ANSWER, question),
        )
        self._save_answer(arm, question, answer, started)
        return answer

    def _retrieve_hybrid_vertex(self, question: Question) -> list[ScoredChunk]:
        """Embed the question, search hybrid for 10 candidates, rerank the top 5 with Vertex."""
        tag = self._tag(schemas.HYBRID_VERTEX, schemas.EMBED_QUERY, question)
        vector = self._models.embeddings.embed_query(question.question, tag)
        candidates = model_calls.run_local_stage(
            self._store,
            self._tag(schemas.HYBRID_VERTEX, schemas.HYBRID_SEARCH, question),
            _LANCEDB,
            lambda: self._index.search_hybrid(
                vector, question.question, self._filings, self._semantic_weight
            ),
        )
        return self._rerank(schemas.HYBRID_VERTEX, question, candidates)

    def _retrieve_hybrid_decisions(self, question: Question) -> list[ScoredChunk]:
        """Rate `hybrid_vertex`'s 10 candidates with Decisions; all 10 stored, top 5 as context."""
        ids = self._read_candidates(schemas.HYBRID_VERTEX, question)
        chunks = [self._chunks[chunk_id] for chunk_id in ids]
        tag = self._tag(schemas.HYBRID_DECISIONS, "decisions_rerank", question)
        # One failed rating leaves no ranking worth keeping: the question is retried whole.
        with ThreadPoolExecutor(max_workers=RELEVANCE_WORKERS) as pool:
            p_yes = pool.map(
                lambda chunk: self._models.decisions.relevance(question.question, chunk, tag),
                chunks,
            )
            scored = [ScoredChunk(chunk_id, p) for chunk_id, p in zip(ids, p_yes, strict=True)]
        ranked = sorted(scored, key=lambda chunk: (-chunk.score, chunk.chunk_id))
        self._save(schemas.HYBRID_DECISIONS, question, ranked, ranked[:CONTEXT_COUNT])
        return ranked[:CONTEXT_COUNT]

    def _answer_full_context(
        self, question: Question, message: str, started: float, first_after_warm_up: bool
    ) -> model_calls.Answer:
        """Answer with the full context; a later call under half cached is a re-warm."""
        tag = self._tag(schemas.FULL_CONTEXT, schemas.SUBQ_ANSWER, question)
        answer = self._models.subq.answer_from_full_context(message, question.question, tag)
        rewarm = (
            not first_after_warm_up
            and answer.tokens_cached < REWARM_CACHED_SHARE * answer.tokens_in
        )
        if rewarm:
            self._store.rebook_last_call(tag, schemas.CACHE_REWARM)
        state = schemas.STATE_REWARM if rewarm else schemas.STATE_WARM
        self._save_answer(schemas.FULL_CONTEXT, question, answer, started, state)
        return answer

    def _rerank(
        self, arm: str, question: Question, candidates: Sequence[ScoredChunk]
    ) -> list[ScoredChunk]:
        """Rerank the candidates with Vertex; store them and the top 5 as context."""
        ranking = self._models.ranking
        if ranking is None:
            raise ValueError(f"{arm} needs the Vertex ranking, which was not built")
        chunks = [self._chunks[candidate.chunk_id] for candidate in candidates]
        tag = self._tag(arm, "vertex_rerank", question)
        context = ranking.rank(question.question, chunks, CONTEXT_COUNT, tag)
        self._save(arm, question, candidates, context)
        return context

    def _save_answer(
        self,
        arm: str,
        question: Question,
        answer: model_calls.Answer,
        started: float,
        cache_state: str = "",
    ) -> None:
        """Store the answer with its wall time since `started`."""
        record = AnswerRecord(
            run_id=self._run_id,
            arm=arm,
            question_id=question.question_id,
            answer_text=answer.text,
            finish_reason=answer.finish_reason,
            e2e_ms=(time.perf_counter() - started) * 1000,
            cache_state=cache_state or None,
        )
        self._store.save_answer(record)

    def _save(
        self,
        arm: str,
        question: Question,
        candidates: Sequence[ScoredChunk],
        context: Sequence[ScoredChunk],
    ) -> None:
        """Store the `candidates` and `context` stages with each chunk's gold hit."""
        for stage, ranked in ((CANDIDATES, candidates), (CONTEXT, context)):
            rows = [(c.chunk_id, c.score, self._covers_gold(question, c)) for c in ranked]
            self._store.save_retrievals(self._run_id, arm, question.question_id, stage, rows)

    def _read_candidates(self, arm: str, question: Question) -> list[str]:
        """Read the chunk_ids of an arm's stored `candidates` for the question, best first."""
        return self._store.read_retrieval(self._run_id, arm, question.question_id, CANDIDATES)

    def _covers_gold(self, question: Question, item: ScoredChunk) -> bool:
        """Tell whether a retrieved chunk covers a gold page of the question."""
        chunk = self._chunks[item.chunk_id]
        span = PageSpan(chunk.doc_name, chunk.page_start, chunk.page_end)
        return chunk_covers_gold(question.gold_pages, span)

    def _tag(self, arm: str, stage: str, question: Question) -> CallTag:
        """Return the query-phase tag of one stage of a question."""
        return CallTag(self._run_id, arm, schemas.QUERY, stage, question.question_id)
