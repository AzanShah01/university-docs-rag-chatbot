"""Embedding backends.

``SentenceTransformerEmbedder`` is the real semantic backend used by the
Streamlit app and the API default. ``HashingEmbedder`` is a deterministic,
dependency-light lexical baseline used only for tests, CI, and the labelled
sample evaluation so those checks do not download a model. It is not a
replacement for semantic embeddings and the README says so explicitly.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts, **kwargs): ...


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder for tests/evaluation."""

    def __init__(self, dimensions: int = 1024) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def encode(self, texts, **_kwargs) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        vectors = np.zeros((len(texts), self.dimensions), dtype="float32")
        for row, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", str(text).lower())
            features = tokens + [
                f"{left}_{right}" for left, right in zip(tokens, tokens[1:])
            ]
            for feature in features:
                digest = hashlib.sha256(feature.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                # Unsigned counts keep this lexical baseline interpretable;
                # signed hashing caused avoidable cancellations on short text.
                vectors[row, index] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


def load_sentence_transformer(model_name: str):
    """Load the local Sentence Transformers model, downloading once if needed."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except (OSError, ValueError):
        return SentenceTransformer(model_name)


def build_embedder(backend: str, model_name: str):
    if backend == "hashing":
        return HashingEmbedder()
    return load_sentence_transformer(model_name)
