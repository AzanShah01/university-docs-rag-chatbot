"""Application settings.

The module-level constants preserve the original Streamlit behaviour.
``Settings.from_env`` is used by the FastAPI service so deployment values can
be changed without editing code. No setting is a secret and no paid API is
required by default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 5
MIN_SIMILARITY_SCORE = 0.20
MIN_KEYWORD_OVERLAP = 1
SECTION_QUERY_MAX_WORDS = 6
EMBEDDING_BATCH_SIZE = 64


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the API service."""

    embedding_backend: str = "sentence-transformer"
    embedding_model: str = EMBEDDING_MODEL
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = TOP_K
    min_similarity_score: float = MIN_SIMILARITY_SCORE
    max_upload_mb: int = 20
    max_files_per_request: int = 10
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        backend = os.getenv("EMBEDDING_BACKEND", "sentence-transformer").strip().lower()
        if backend not in {"sentence-transformer", "hashing"}:
            backend = "sentence-transformer"
        return cls(
            embedding_backend=backend,
            embedding_model=os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL),
            chunk_size=max(50, _int_env("CHUNK_SIZE", CHUNK_SIZE)),
            chunk_overlap=max(0, _int_env("CHUNK_OVERLAP", CHUNK_OVERLAP)),
            top_k=min(20, max(1, _int_env("TOP_K", TOP_K))),
            min_similarity_score=_float_env(
                "MIN_SIMILARITY_SCORE", MIN_SIMILARITY_SCORE
            ),
            max_upload_mb=max(1, _int_env("MAX_UPLOAD_MB", 20)),
            max_files_per_request=max(1, _int_env("MAX_FILES_PER_REQUEST", 10)),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
