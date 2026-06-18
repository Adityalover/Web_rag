from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency guard
    load_dotenv = None


if load_dotenv:
    load_dotenv()


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    search_results: int = _int_env("WEB_RAG_SEARCH_RESULTS", 5)
    chunk_size: int = _int_env("WEB_RAG_CHUNK_SIZE", 900)
    chunk_overlap: int = _int_env("WEB_RAG_CHUNK_OVERLAP", 150)
    top_k: int = _int_env("WEB_RAG_TOP_K", 5)
    request_timeout: int = _int_env("WEB_RAG_REQUEST_TIMEOUT", 15)
