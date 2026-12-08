"""Composition root and CLI: the only module that reads settings and builds clients."""

import argparse
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import google.auth
import lancedb
import requests
import tiktoken
from google import genai
from google.auth.transport.requests import AuthorizedSession, Request
from google.genai import types
from openai import OpenAI
from pydantic import SecretStr
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from multirag_eval import model_calls
from multirag_eval.arms import VERTEX_ARMS, Models
from multirag_eval.config import Settings, load_settings
from multirag_eval.corpus.build import CorpusPaths, build_corpus, trim_corpus
from multirag_eval.corpus.financebench import QUESTIONS_PATH, FinanceBenchSource, load_questions
from multirag_eval.corpus.tokens import ENCODING_NAME, TokenCounter
from multirag_eval.evaluation.corrections import (
    apply_corrections,
    create_corrected_run,
    read_run_corrections,
    summarise_corrections,
    write_corrected_report,
)
from multirag_eval.evaluation.judging import (
    export_round,
    ingest_round,
    read_judge_brief,
    resolve_run,
)
from multirag_eval.evaluation.report import (
    format_accuracy_table,
    label_arm,
    load_reference,
    summarise_run,
    write_report,
)
from multirag_eval.model_calls import AuthError, Decisions, GeminiEmbeddings, SubQ, VertexRanking
from multirag_eval.preparation import prepare
from multirag_eval.retrieval.lance_index import DEFAULT_SEMANTIC_WEIGHT
from multirag_eval.runner import ArmAborted, Runner
from multirag_eval.schemas import ARMS
from multirag_eval.store import Store, connect, mask_secrets

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_CODES: dict[type[Exception], int] = {AuthError: 3, ArmAborted: 4}
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DATABASE_FILE = "benchmark.sqlite"
LANCEDB_DIR = "lancedb"
JUDGING_DIR = "judging"
REPORTS_DIR = "reports"
SUBQ_BASE_URL = "https://api.subq.ai/v1"
SUBQ_MAX_RETRIES = 8
SUBQ_TIMEOUT_S = 900
GENAI_RETRY_ATTEMPTS = 5
# Vertex AI serves `gemini-embedding-2` only in the `global`, `us` and `eu` locations.
EMBEDDING_LOCATION = "global"
DECISIONS_API_VERSION = "v1beta"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
ADC_RETRY = Retry(
    total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["POST"]
)

Handler = Callable[[argparse.Namespace, Settings, CorpusPaths], int]


class SetupError(Exception):
    """A missing key or model the owner must fix; its message holds no setting value."""


class _KeyMaskingFilter(logging.Filter):
    """Mask each key value (`keys`) in every record: message, args, traceback."""

    def __init__(self, keys: Sequence[str]) -> None:
        super().__init__()
        self._keys = keys

    def filter(self, record: logging.LogRecord) -> bool:
        """Mask the record in place and let it through."""
        record.msg = mask_secrets(record.getMessage(), self._keys)
        record.args = None
        if record.exc_info:
            traceback = logging.Formatter().formatException(record.exc_info)
            record.exc_text = mask_secrets(traceback, self._keys)
        return True


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the command and translate failures into exit codes.

    Args:
        argv: Arguments without the program name; defaults to `sys.argv[1:]`.

    Returns:
        0 on success, 1 on a setup or unexpected error, else the code of `EXIT_CODES`.
    """
    args = _build_parser().parse_args(argv)
    handler = logging.StreamHandler(sys.stderr)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, handlers=[handler])
    logging.captureWarnings(True)
    try:
        settings = load_settings()
        handler.addFilter(_KeyMaskingFilter(_key_values(settings)))
        paths = CorpusPaths(data_dir=settings.data_dir, benchmark_dir=settings.benchmark_dir)
        return HANDLERS[args.command](args, settings, paths)
    except SetupError as error:
        logger.error("%s: %s", args.command, error)
        return EXIT_FAILURE
    except Exception as error:
        logger.exception("%s failed", args.command)
        return EXIT_CODES.get(type(error), EXIT_FAILURE)


def _run_preflight(args: argparse.Namespace, settings: Settings, paths: CorpusPaths) -> int:
    """Run the free F8 checks and print one pass or fail line per check."""
    checks: dict[str, Callable[[], str]] = {
        "subq": lambda: _check_subq(_build_subq_client(settings)),
        "embeddings": lambda: _check_embeddings(_build_embedding_client(settings)),
        "decisions": lambda: _check_decisions(_build_decisions_client(settings)),
        "adc": lambda: _check_adc(_build_adc_session()),
    }
    failed = 0
    for name, check in checks.items():
        try:
            print(f"PASS {name}: {check()}")
        except Exception as error:
            failed += 1
            print(f"FAIL {name}: {_describe(error)}")
    return EXIT_FAILURE if failed else EXIT_OK


def _run_corpus(args: argparse.Namespace, settings: Settings, paths: CorpusPaths) -> int:
    """Build the corpus files, skipping every step whose output exists, then trim if asked."""
    counter = _build_token_counter()
    with requests.Session() as session:
        build_corpus(paths, FinanceBenchSource(session), counter)
    connect(settings.data_dir / DATABASE_FILE).close()
    if args.trim_ratio is not None:
        trimmed = trim_corpus(
            paths,
            counter,
            args.trim_ratio,
            model_calls.ANSWER_SYSTEM_PROMPT,
            model_calls.build_question_message,
        )
        logger.info("trim: manifest finalised, dropped %s", trimmed or "nothing")
    return EXIT_OK


def _run_prepare(args: argparse.Namespace, settings: Settings, paths: CorpusPaths) -> int:
    """Embed the filings' missing chunks and rebuild the LanceDB table."""
    store, counter = _build_store(settings), _build_token_counter()
    embeddings = GeminiEmbeddings(_build_embedding_client(settings), store, counter)
    db = lancedb.connect(settings.data_dir / LANCEDB_DIR)
    prepare(paths, args.filings, embeddings, store, db)
    return EXIT_OK


def _run_run(args: argparse.Namespace, settings: Settings, paths: CorpusPaths) -> int:
    """Answer the run's pending questions with one arm."""
    store, counter = _build_store(settings), _build_token_counter()
    models = _build_models(settings, store, counter, args.arm)
    db = lancedb.connect(settings.data_dir / LANCEDB_DIR)
    runner = Runner(paths, models, db, store, counter, time.sleep)
    runner.run(args.run, args.arm, args.filings, args.limit, args.semantic_weight)
    return EXIT_OK


def _run_judge(args: argparse.Namespace, settings: Settings, paths: CorpusPaths) -> int:
    """Create a corrected-key run, export or ingest a round, or resolve; exit 1 on a rejected file.

    A run made by `judge correct` is exported against its corrected golden answers.
    """
    store, root = _build_store(settings), settings.data_dir / JUDGING_DIR
    if args.step == "correct":
        count = create_corrected_run(store, root, args.run, args.corrections, args.corrected_run)
        logger.info("copied %d answers of %s to %s", count, args.run, args.corrected_run)
        return EXIT_OK
    if args.step == "resolve":
        logger.info("resolved %s: %s", args.run, dict(resolve_run(store, args.run)))
        return EXIT_OK
    if args.step == "export":
        questions = load_questions(paths.raw_file(QUESTIONS_PATH))
        by_id = {question.question_id: question for question in questions}
        by_id = apply_corrections(by_id, read_run_corrections(root, args.run))
        count = export_round(store, by_id, root, args.run, args.round, read_judge_brief())
        logger.info("exported %d items to %s/%s/%s", count, root, args.run, args.round)
        return EXIT_OK
    rejected = ingest_round(store, root, args.run, args.round)
    for problem in rejected:
        logger.error("rejected: %s", problem)
    return EXIT_FAILURE if rejected else EXIT_OK


def _run_report(args: argparse.Namespace, settings: Settings, paths: CorpusPaths) -> int:
    """Write `data/reports/results_{run}.md`; print each arm's strict accuracy and the weight.

    With `--corrected-run` it writes `results_{corrected_run}.md` instead, the corrected-key
    report, and prints the accuracy under both keys.
    """
    store = _build_store(settings)
    if args.corrected_run:
        root = settings.data_dir / JUDGING_DIR
        summary = summarise_corrections(store, root, args.run, args.corrected_run)
        output_path = settings.data_dir / REPORTS_DIR / f"results_{args.corrected_run}.md"
        write_corrected_report(args.run, summary, output_path)
        print(format_accuracy_table(summary["accuracy"], ("original", "corrected")))
    else:
        reference = load_reference(paths, _build_token_counter())
        summary = summarise_run(store, args.run, reference)
        output_path = settings.data_dir / REPORTS_DIR / f"results_{args.run}.md"
        write_report(summary, output_path)
        print(format_accuracy_table(summary["quality"]["arms"], ("",)))
    scope = store.read_run(args.run)
    if scope is not None:
        print(f"semantic weight: {scope.semantic_weight}")
    print(f"wrote {output_path}")
    return EXIT_OK


HANDLERS: dict[str, Handler] = {
    "preflight": _run_preflight,
    "corpus": _run_corpus,
    "prepare": _run_prepare,
    "run": _run_run,
    "judge": _run_judge,
    "report": _run_report,
}


def _check_subq(client: OpenAI) -> str:
    """List SubQ models (free) and require the answering model among them."""
    model = model_calls.SUBQ_MODEL
    if model not in {listed.id for listed in client.models.list()}:
        raise SetupError(f"{model} is not listed by GET /v1/models")
    return f"{model} listed"


def _check_embeddings(client: genai.Client) -> str:
    """Read the embedding model's Vertex AI metadata (free) to prove ADC and the location work."""
    client.models.get(model=model_calls.EMBEDDING_MODEL)
    return f"{model_calls.EMBEDDING_MODEL} found on Vertex AI ({EMBEDDING_LOCATION})"


def _check_decisions(client: genai.Client) -> str:
    """List the Developer API's models (free) to prove the Gemini key works."""
    client.models.list()
    return "models.list() succeeded with the API key"


def _check_adc(session: AuthorizedSession) -> str:
    """Obtain an access token from Application Default Credentials."""
    session.credentials.refresh(Request())
    if not session.credentials.token:
        raise SetupError("ADC returned no access token")
    return "access token obtained"


def _describe(error: Exception) -> str:
    """Reduce a failure to a line that cannot carry a key: our message, else type and status."""
    if isinstance(error, SetupError):
        return str(error)
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return f"{type(error).__name__} {status}" if status else type(error).__name__


def _build_subq_client(settings: Settings) -> OpenAI:
    """Build the OpenAI client at the SubQ base URL with the SDK's retries."""
    return OpenAI(
        api_key=_require_key(settings.subq_api_key, "SUBQ_API_KEY"),
        base_url=SUBQ_BASE_URL,
        max_retries=SUBQ_MAX_RETRIES,
        timeout=SUBQ_TIMEOUT_S,
    )


def _build_embedding_client(settings: Settings) -> genai.Client:
    """Build the Vertex AI client for embeddings on ADC, billed to the project, with retries."""
    retry_options = types.HttpRetryOptions(attempts=GENAI_RETRY_ATTEMPTS)
    # The ADC has no quota project, so the header names the project to bill.
    project = _require_gcp_project(settings)
    headers = {model_calls.USER_PROJECT_HEADER: project}
    return genai.Client(
        vertexai=True,
        project=project,
        location=EMBEDDING_LOCATION,
        http_options=types.HttpOptions(headers=headers, retry_options=retry_options),
    )


def _build_decisions_client(settings: Settings) -> genai.Client:
    """Build the google-genai client for the Decisions API, which only v1beta serves."""
    return genai.Client(
        api_key=_require_key(settings.gemini_api_key, "GEMINI_API_KEY"),
        http_options=types.HttpOptions(api_version=DECISIONS_API_VERSION),
    )


def _build_adc_session() -> AuthorizedSession:
    """Build the ADC session for Vertex AI Search Ranking, retrying POSTs on 429 and 5xx."""
    credentials, _ = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
    session = AuthorizedSession(credentials)
    session.mount("https://", HTTPAdapter(max_retries=ADC_RETRY))
    return session


def _build_store(settings: Settings) -> Store:
    """Open the benchmark database; it masks the keys out of every stored error."""
    return Store(connect(settings.data_dir / DATABASE_FILE), _key_values(settings))


def _build_models(settings: Settings, store: Store, counter: TokenCounter, arm: str) -> Models:
    """Build the model requests of a run; the ADC session only for the arms that call Vertex."""
    ranking = None
    if arm in VERTEX_ARMS:
        ranking = VertexRanking(
            _build_adc_session(), _require_gcp_project(settings), store, counter
        )
    return Models(
        subq=SubQ(_build_subq_client(settings), store, counter),
        embeddings=GeminiEmbeddings(_build_embedding_client(settings), store, counter),
        ranking=ranking,
        decisions=Decisions(_build_decisions_client(settings), store, counter),
    )


def _key_values(settings: Settings) -> list[str]:
    """Return the configured key values, the only place that unwraps them for masking."""
    keys = (settings.subq_api_key, settings.gemini_api_key)
    return [key.get_secret_value() for key in keys if key]


def _build_token_counter() -> TokenCounter:
    """Build the o200k token counter."""
    return TokenCounter(tiktoken.get_encoding(ENCODING_NAME))


def _require_key(key: SecretStr | None, name: str) -> str:
    """Return the key's value, or raise a `SetupError` naming the missing variable."""
    if key is None:
        raise SetupError(f"{name} is not set in .env")
    return key.get_secret_value()


def _require_gcp_project(settings: Settings) -> str:
    """Return the Google Cloud project, or raise a `SetupError` naming `GCP_PROJECT`."""
    if not settings.gcp_project:
        raise SetupError("GCP_PROJECT is not set in .env")
    return settings.gcp_project


def _split_filings(text: str) -> list[str]:
    """Parse `A,B,C` into doc_names."""
    return [name.strip() for name in text.split(",") if name.strip()]


def _parse_weight(text: str) -> float:
    """Parse a semantic weight in [0, 1]."""
    weight = float(text)
    if not 0 <= weight <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not in [0, 1]")
    return weight


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument tree of every command."""
    parser = argparse.ArgumentParser(prog="multirag-eval", description="MultiRAG-Eval benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="check the keys and ADC with free calls (F8)")
    corpus = commands.add_parser("corpus", help="fetch, parse, select and chunk (free)")
    corpus.add_argument("--trim-ratio", type=float, metavar="R", help="trim and finalise")
    prepare = commands.add_parser("prepare", help="embed missing chunks, rebuild LanceDB (paid)")
    prepare.add_argument("--filings", type=_split_filings, metavar="A,B,C")
    run = commands.add_parser("run", help="answer the run's questions with one arm (paid)")
    run.add_argument("--run", required=True, metavar="NAME")
    arm_help = "; ".join(f"{arm} = {label_arm(arm)}" for arm in ARMS)
    run.add_argument("--arm", required=True, choices=ARMS, help=arm_help)
    run.add_argument("--filings", type=_split_filings, metavar="A,B,C")
    run.add_argument("--limit", type=int, metavar="N")
    run.add_argument(
        "--semantic-weight",
        type=_parse_weight,
        metavar="W",
        help=(
            "vector share of the hybrid fusion, in [0, 1]; BM25 gets the rest "
            f"(default {DEFAULT_SEMANTIC_WEIGHT} on the run's first call, then the stored weight)"
        ),
    )
    judge = commands.add_parser("judge", help="blind judging files (free)")
    judge_steps = judge.add_subparsers(dest="step", required=True)
    for step in ("export", "ingest"):
        judge_step = judge_steps.add_parser(step, help=f"{step} one judging round")
        judge_step.add_argument("--run", required=True, metavar="NAME")
        judge_step.add_argument("--round", required=True, choices=["primary", "tiebreak"])
    resolve = judge_steps.add_parser("resolve", help="resolve the final verdicts")
    resolve.add_argument("--run", required=True, metavar="NAME")
    correct = judge_steps.add_parser("correct", help="copy a run's answers to a corrected-key run")
    correct.add_argument("--run", required=True, metavar="NAME")
    correct.add_argument("--corrections", required=True, type=Path, metavar="PATH")
    correct.add_argument("--as", required=True, dest="corrected_run", metavar="NAME")
    report = commands.add_parser("report", help="write data/reports/results_{NAME}.md (free)")
    report.add_argument("--run", required=True, metavar="NAME")
    report.add_argument(
        "--corrected-run",
        metavar="NAME",
        help="write the corrected-key report data/reports/results_{NAME}.md instead",
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
