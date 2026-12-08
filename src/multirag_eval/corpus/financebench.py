"""Download FinanceBench metadata and PDFs and load questions."""

import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import requests
from pydantic import BaseModel

from multirag_eval.schemas import Question

REPO = "patronus-ai/financebench"
HEAD_COMMIT_URL = f"https://api.github.com/repos/{REPO}/commits/HEAD"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"
QUESTIONS_PATH = "data/financebench_open_source.jsonl"
DOCUMENTS_PATH = "data/financebench_document_information.jsonl"
PDF_PATH = "pdfs/{doc_name}.pdf"
PDF_MAGIC = b"%PDF"
RETRY_WAITS_S = (2, 4, 8)
REQUEST_TIMEOUT_S = 120
FORMS = {
    "10k": "10-K",
    "10q": "10-Q",
    "8k": "8-K",
    "Earnings": "Earnings release",
    "10k_annualreport": "Annual report",
}
_QUARTER = re.compile(r"\d{4}Q([1-4])")


class Document(BaseModel, frozen=True):
    """One FinanceBench document from the document-info file.

    Args:
        doc_name: FinanceBench document name.
        company: Company name.
        doc_type: FinanceBench document type (`10k`, `10q`, `8k`, ...).
        doc_period: Fiscal year.
    """

    doc_name: str
    company: str
    doc_type: str
    doc_period: int

    @property
    def form(self) -> str:
        """Return the display form, such as `10-K` or `Earnings release`."""
        return FORMS[self.doc_type]

    @property
    def period(self) -> str:
        """Return the display period: the year, plus ` Q{n}` for a quarterly doc_name."""
        quarter = _QUARTER.search(self.doc_name)
        return f"{self.doc_period} Q{quarter.group(1)}" if quarter else str(self.doc_period)


class FinanceBenchSource:
    """Read-only access to the FinanceBench GitHub repository.

    Args:
        session: HTTP session used for every request.
        sleep: Waits between retries; injected so tests do not wait.
    """

    def __init__(self, session: requests.Session, sleep: Callable[[float], None] = time.sleep):
        self._session = session
        self._sleep = sleep

    def resolve_head_sha(self) -> str:
        """Return the head commit sha of the default branch.

        Raises:
            requests.HTTPError: If GitHub answers with an error status.
        """
        response = self._session.get(HEAD_COMMIT_URL, timeout=REQUEST_TIMEOUT_S)
        response.raise_for_status()
        return response.json()["sha"]

    def download(self, sha: str, repo_path: str, destination: Path) -> None:
        """Download one repository file at a commit, retrying transient failures.

        The file is written to a temporary name and renamed, so a failure leaves nothing.

        Args:
            sha: Commit to read from.
            repo_path: Path of the file inside the repository.
            destination: Local file to write.

        Raises:
            requests.RequestException: If the last attempt fails.
            ValueError: If a PDF does not start with `%PDF` (for example a Git LFS pointer).
        """
        url = RAW_URL.format(repo=REPO, sha=sha, path=repo_path)
        content = self._fetch_with_retries(url)
        if destination.suffix == ".pdf" and not content.startswith(PDF_MAGIC):
            raise ValueError(f"{url} is not a PDF")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.part")
        temporary.write_bytes(content)
        temporary.replace(destination)

    def _fetch_with_retries(self, url: str) -> bytes:
        """GET a URL, retrying after each wait of `RETRY_WAITS_S`."""
        for wait in RETRY_WAITS_S:
            try:
                return self._get(url)
            except requests.RequestException:
                self._sleep(wait)
        return self._get(url)

    def _get(self, url: str) -> bytes:
        """GET a URL and return its body."""
        response = self._session.get(url, timeout=REQUEST_TIMEOUT_S)
        response.raise_for_status()
        return response.content


def load_documents(path: Path) -> dict[str, Document]:
    """Read the document-info file.

    Args:
        path: The local `financebench_document_information.jsonl`.

    Returns:
        Every document, keyed by doc_name.
    """
    documents = [Document.model_validate(record) for record in _read_jsonl(path)]
    return {document.doc_name: document for document in documents}


def load_questions(path: Path) -> list[Question]:
    """Read the open-source question file.

    Args:
        path: The local `financebench_open_source.jsonl`.

    Returns:
        Every question with its distinct evidence pages, sorted by FinanceBench id.
    """
    questions = [_to_question(record) for record in _read_jsonl(path)]
    return sorted(questions, key=lambda question: question.question_id)


def _to_question(record: dict) -> Question:
    """Build a question from one FinanceBench record."""
    gold_pages = {
        (evidence["doc_name"], evidence["evidence_page_num"]) for evidence in record["evidence"]
    }
    return Question(
        question_id=record["financebench_id"],
        doc_name=record["doc_name"],
        company=record["company"],
        question=record["question"],
        golden_answer=record["answer"],
        question_type=record["question_type"],
        question_reasoning=record["question_reasoning"],
        gold_pages=sorted(gold_pages),
    )


def _read_jsonl(path: Path) -> list[dict]:
    """Read one JSON object per non-blank line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
