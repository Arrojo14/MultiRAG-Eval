"""The GET routes of the document preparation view (`/api/preparation`)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response

from dashboard.api.corpus_snapshot import CorpusReader
from dashboard.api.preparation.examples import (
    build_judging_view,
    build_question_example,
    list_golden_questions,
    read_financebench_records,
)
from dashboard.api.preparation.full_context import build_full_context_view
from dashboard.api.preparation.models import (
    FullContextView,
    JudgingView,
    PageTraceView,
    PreparationOverview,
    QuestionExample,
    QuestionSummary,
)
from dashboard.api.preparation.overview import PreparationOverviewBuilder
from dashboard.api.preparation.pages import build_page_view, render_page_png
from dashboard.api.preparation.sources import PreparationSources
from dashboard.api.read_only_store import ReadOnlyDatabase
from multirag_eval.corpus.financebench import QUESTIONS_PATH
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.store import Store

PNG_MEDIA_TYPE = "image/png"


def build_preparation_router(
    database: ReadOnlyDatabase,
    sources: PreparationSources,
    reader: CorpusReader,
    overview: PreparationOverviewBuilder,
    counter: TokenCounter,
) -> APIRouter:
    """Build the router of the preparation view; every route only reads.

    Args:
        database: The read-only benchmark database.
        sources: File locations outside the corpus.
        reader: Corpus file reader, reloading changed files on the next request.
        overview: Builder of the coverage overview.
        counter: o200k counter.

    Returns:
        The router with every `/api/preparation` route.
    """
    router = APIRouter(prefix="/api/preparation")
    paths = sources.corpus
    ReadStore = Annotated[Store, Depends(database.store)]

    @router.get("/overview")
    def get_overview(store: ReadStore) -> PreparationOverview:
        """Give the chunking rules, coverage per filing, checks and index status."""
        return overview.build(store)

    @router.get("/pages/{doc_name}/{page_index}")
    def get_page(doc_name: str, page_index: int) -> PageTraceView:
        """Give one parsed page with the chunks cut from it."""
        return build_page_view(reader.load(), paths, doc_name, page_index)

    @router.get("/pages/{doc_name}/{page_index}/image", response_class=Response)
    def get_page_image(doc_name: str, page_index: int) -> Response:
        """Render the original PDF page as a PNG."""
        reader.load().filing(doc_name)
        return Response(render_page_png(paths, doc_name, page_index), media_type=PNG_MEDIA_TYPE)

    @router.get("/full-context")
    def get_full_context(store: ReadStore) -> FullContextView:
        """Give how the full-context message is rendered from the parsed pages."""
        return build_full_context_view(reader.load(), store, counter)

    @router.get("/questions")
    def get_questions(store: ReadStore) -> list[QuestionSummary]:
        """List the golden questions, those a run asks first."""
        return list_golden_questions(reader.load(), store)

    @router.get("/questions/{question_id}")
    def get_question(question_id: str, store: ReadStore) -> QuestionExample:
        """Give one golden question with its evidence chunks and stored answers."""
        records = read_financebench_records(paths.raw_file(QUESTIONS_PATH))
        return build_question_example(reader.load(), records, store, question_id)

    @router.get("/judging")
    def get_judging(store: ReadStore) -> JudgingView:
        """Give the judging labels, rounds, resolution rule and judge brief."""
        return build_judging_view(store)

    return router
