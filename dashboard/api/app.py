"""Create the read-only FastAPI application over the benchmark files."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from dashboard.api.corpus_snapshot import CorpusReader
from dashboard.api.errors import NotFoundError
from dashboard.api.preparation.overview import PreparationOverviewBuilder
from dashboard.api.preparation.routes import build_preparation_router
from dashboard.api.preparation.sources import PreparationSources
from dashboard.api.read_only_store import ReadOnlyDatabase
from dashboard.api.routes import build_router
from multirag_eval.corpus.tokens import TokenCounter

JUDGING_DIRECTORY = "judging"


def create_app(
    database: ReadOnlyDatabase, sources: PreparationSources, counter: TokenCounter
) -> FastAPI:
    """Build the dashboard API.

    Args:
        database: The read-only benchmark database.
        sources: Corpus, index and test locations.
        counter: o200k counter, for the recount check and the window estimate.

    Returns:
        An application with only GET routes.
    """
    reader = CorpusReader(sources.corpus, counter)
    overview = PreparationOverviewBuilder(reader, sources, counter)
    judging_dir = sources.corpus.data_dir / JUDGING_DIRECTORY
    app = FastAPI(title="MultiRAG-Eval dashboard")
    app.include_router(build_router(database, reader, judging_dir))
    app.include_router(build_preparation_router(database, sources, reader, overview, counter))
    app.add_exception_handler(NotFoundError, _not_found)
    return app


async def _not_found(_: Request, error: Exception) -> JSONResponse:
    """Translate an unknown run, question, filing or page, or a missing corpus, into a 404."""
    return JSONResponse(status_code=404, content={"detail": f"not found: {error}"})
