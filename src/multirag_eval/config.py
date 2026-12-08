"""Settings read from the environment and the .env file."""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, SecretStr

DEFAULT_ENV_FILE = Path(".env")


class Settings(BaseModel, frozen=True):
    """Per-environment values; a missing key or project stays None for preflight to report.

    Args:
        subq_api_key: SubQ API key.
        gemini_api_key: Gemini Developer API key used for Decisions.
        gcp_project: Google Cloud project that serves and bills Vertex AI (embeddings, ranking);
            required by every command that calls Vertex AI.
        data_dir: Directory for ignored data (raw, parsed, caches, databases).
        benchmark_dir: Directory for the tracked reproducibility artefacts.
    """

    subq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    gcp_project: str | None = None
    data_dir: Path = Path("data")
    benchmark_dir: Path = Path("benchmark")


def load_settings(env_file: Path = DEFAULT_ENV_FILE) -> Settings:
    """Load settings from the env file, overridden by the process environment.

    Args:
        env_file: Path of the dotenv file; a missing file is ignored.

    Returns:
        The settings, with defaults for every optional variable that is not set.
    """
    values = {**dotenv_values(env_file), **os.environ}
    overrides = {
        "subq_api_key": values.get("SUBQ_API_KEY"),
        "gemini_api_key": values.get("GEMINI_API_KEY"),
        "gcp_project": values.get("GCP_PROJECT"),
        "data_dir": values.get("DATA_DIR"),
        "benchmark_dir": values.get("BENCHMARK_DIR"),
    }
    return Settings(**{name: value for name, value in overrides.items() if value})
