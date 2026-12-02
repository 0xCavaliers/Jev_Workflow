"""Small HTTP client for Jev / System One decisions.

Credentials are read from ``TYPESAFE_API_KEY``.  For command-line runs this
module also reads the repository ``.env`` without overwriting variables that
are already present in the process environment.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx


DEFAULT_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-latest"


class JevError(RuntimeError):
    """Raised when a Jev decision cannot be obtained."""


def _load_project_dotenv() -> None:
    """Load simple KEY=VALUE entries from the project .env, if present."""
    project_root = Path(__file__).resolve().parents[2]
    paths = [project_root / ".env", project_root.parent / ".env"]
    path = next((candidate for candidate in paths if candidate.is_file()), None)
    if path is None:
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


class JevClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        retries: int = 3,
    ) -> None:
        _load_project_dotenv()
        self.api_key = (api_key or os.environ.get("TYPESAFE_API_KEY", "")).strip()
        if not self.api_key:
            raise JevError(
                "TYPESAFE_API_KEY is missing; set it in the process environment "
                "or in the project .env file"
            )
        self.endpoint = endpoint
        self.model = model
        self.timeout = float(timeout)
        self.retries = max(1, int(retries))

    def decide(self, *, state: Any, questions: dict[str, dict]) -> dict:
        payload = {"model": self.model, "state": state, "questions": questions}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = httpx.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code in {429, 529} and attempt + 1 < self.retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise JevError("Jev returned a non-object JSON response")
                return body
            except (httpx.HTTPError, ValueError, JevError) as exc:
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(2 ** attempt, 8))
        raise JevError(f"Jev request failed after {self.retries} attempts: {last_error}")


def get_answers(response: dict) -> dict:
    """Accept both documented response envelopes used by Jev deployments."""
    answers = response.get("answers")
    if isinstance(answers, dict):
        return answers
    result = response.get("result")
    if isinstance(result, dict) and isinstance(result.get("answers"), dict):
        return result["answers"]
    raise JevError("Jev response does not contain an answers object")
