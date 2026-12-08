"""How the full-context arm's single context message is rendered from the parsed pages."""

from collections.abc import Sequence

from dashboard.api.corpus_snapshot import CorpusSnapshot
from dashboard.api.preparation.models import ContextFiling, ContextRun, FullContextView
from multirag_eval.corpus.rendering import FILING_SEPARATOR, render_context_message, render_filing
from multirag_eval.corpus.selection import WINDOW_LIMIT_TOKENS, estimate_window_tokens
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.model_calls import ANSWER_SYSTEM_PROMPT, build_question_message
from multirag_eval.runner import DEFAULT_SUBQ_RATIO
from multirag_eval.store import RunScope, Store

HEAD_CHARS = 1500
JUNCTION_BEFORE_CHARS = 300
JUNCTION_AFTER_CHARS = 400
QUESTION_PLACEHOLDER = "{question}"
EXCERPT_FILINGS = 2


def build_full_context_view(
    snapshot: CorpusSnapshot, store: Store, counter: TokenCounter
) -> FullContextView:
    """Describe the context message of the manifest and of every run, and show a real excerpt.

    Args:
        snapshot: The corpus files.
        store: The benchmark database, for the runs' scopes.
        counter: o200k counter for the prompts and the questions.

    Returns:
        The rendering rules, the filing order, the window arithmetic and the start of the message
        rendered now from the parsed pages (no context file exists).
    """
    manifest = snapshot.reference.manifest
    ratio = manifest.subq_ratio or DEFAULT_SUBQ_RATIO
    estimate = WindowEstimate(snapshot, counter, ratio)
    scopes = _read_scopes(store)
    head, before, after = _render_excerpt(snapshot)
    return FullContextView(
        preamble_example=render_context_message([""] * len(manifest.filings)).split(
            FILING_SEPARATOR
        )[0],
        filing_separator=FILING_SEPARATOR,
        question_template=build_question_message(QUESTION_PLACEHOLDER),
        system_prompt=ANSWER_SYSTEM_PROMPT,
        runs=[
            estimate.for_run(run_id, scope.filings, scope.question_ids)
            for run_id, scope in scopes.items()
        ],
        filings=[
            ContextFiling(
                order=filing.order,
                doc_name=filing.doc_name,
                form=filing.form,
                period=filing.period,
                pages=filing.page_count,
                block_tokens=filing.tokens,
                question_count=filing.question_count,
                run_ids=[
                    run_id for run_id, scope in scopes.items() if filing.doc_name in scope.filings
                ],
            )
            for filing in manifest.filings
        ],
        manifest_final=manifest.final,
        subq_ratio=manifest.subq_ratio,
        ratio_used=ratio,
        trimmed_doc_names=manifest.trimmed_doc_names,
        total_tokens=manifest.total_tokens,
        budget_tokens=manifest.budget_tokens,
        window_limit_tokens=WINDOW_LIMIT_TOKENS,
        estimated_subq_tokens=estimate.tokens(
            len(manifest.filings), manifest.total_tokens, manifest.question_ids
        ),
        head_excerpt=head,
        junction_before=before,
        junction_after=after,
    )


class WindowEstimate:
    """The SubQ window estimate: ratio times the o200k size of the whole prompt.

    Args:
        snapshot: The corpus files, for the golden questions and the manifest filings.
        counter: o200k counter.
        ratio: SubQ tokens per o200k token.
    """

    def __init__(self, snapshot: CorpusSnapshot, counter: TokenCounter, ratio: float) -> None:
        self._snapshot = snapshot
        self._counter = counter
        self._ratio = ratio

    def tokens(self, filings: int, block_tokens: int, question_ids: Sequence[str]) -> int:
        """Estimate the SubQ tokens of the system prompt, context message and longest question.

        Args:
            filings: Filing blocks in the context message.
            block_tokens: o200k tokens of those blocks.
            question_ids: The questions the run may ask.

        Returns:
            The estimate; `WINDOW_LIMIT_TOKENS` is what it must not pass.
        """
        preamble = render_context_message([""] * filings).split(FILING_SEPARATOR)[0]
        counter = self._counter
        return estimate_window_tokens(
            self._ratio,
            counter.count(ANSWER_SYSTEM_PROMPT),
            counter.count(preamble) + block_tokens,
            (
                counter.count(
                    build_question_message(self._snapshot.reference.questions[q].question)
                )
                for q in question_ids
            ),
        )

    def for_run(
        self, run_id: str, filings: Sequence[str], question_ids: Sequence[str]
    ) -> ContextRun:
        """Estimate one run's context message from its own filings and questions.

        Args:
            run_id: The run.
            filings: The run's doc_names.
            question_ids: The run's questions.

        Returns:
            The run's context size and whether it fits the window.
        """
        by_name = {f.doc_name: f for f in self._snapshot.reference.manifest.filings}
        block_tokens = sum(by_name[name].tokens for name in filings)
        estimated = self.tokens(len(filings), block_tokens, question_ids)
        return ContextRun(
            run_id=run_id,
            filings=len(filings),
            block_tokens=block_tokens,
            estimated_subq_tokens=estimated,
            fits_window=estimated <= WINDOW_LIMIT_TOKENS,
        )


def _read_scopes(store: Store) -> dict[str, RunScope]:
    """Read every run's scope, oldest run first."""
    run_ids = [row[0] for row in store.read("SELECT run_id FROM runs ORDER BY created_at, run_id")]
    return {run_id: scope for run_id in run_ids if (scope := store.read_run(run_id))}


def _render_excerpt(snapshot: CorpusSnapshot) -> tuple[str, str | None, str | None]:
    """Render the first filings and cut the head and the junction between the first two."""
    filings = snapshot.reference.manifest.filings[:EXCERPT_FILINGS]
    blocks = [
        render_filing(snapshot.documents[f.doc_name], snapshot.pages[f.doc_name]) for f in filings
    ]
    message = render_context_message(blocks)
    head = message[:HEAD_CHARS]
    if len(blocks) < EXCERPT_FILINGS:
        return head, None, None
    preamble = render_context_message([""] * len(blocks)).split(FILING_SEPARATOR)[0]
    junction = len(preamble) + len(FILING_SEPARATOR) + len(blocks[0])
    before = message[max(0, junction - JUNCTION_BEFORE_CHARS) : junction]
    after = message[junction + len(FILING_SEPARATOR) :][:JUNCTION_AFTER_CHARS]
    return head, before, after
