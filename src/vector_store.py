"""Small in-memory FAISS vector store."""

from __future__ import annotations

import numpy as np

try:
    import faiss
except ImportError:  # pragma: no cover - exercised only without faiss-cpu
    faiss = None  # type: ignore[assignment]

from src.config import TOP_K


class FAISSVectorStore:
    """Store normalized embeddings and retrieve chunks by cosine similarity."""

    def __init__(self) -> None:
        self.index = None
        self._embeddings: np.ndarray | None = None
        self.chunks: list[dict] = []

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype="float32").copy()
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if faiss is not None:
            faiss.normalize_L2(vectors)
        else:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
        return vectors

    def add(self, embeddings: np.ndarray, chunks: list[dict]) -> None:
        """Build an inner-product index from chunks and their embeddings."""
        if not chunks:
            raise ValueError("No chunks were provided for indexing.")
        normalized = self._normalize(embeddings)
        if normalized.shape[0] != len(chunks):
            raise ValueError("The number of embeddings must match the number of chunks.")

        self._embeddings = normalized
        if faiss is not None:
            self.index = faiss.IndexFlatIP(normalized.shape[1])
            self.index.add(normalized)
        else:
            self.index = None
        self.chunks = list(chunks)

    @property
    def is_ready(self) -> bool:
        """Return whether the index contains searchable chunks."""
        return self._embeddings is not None and bool(self.chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = TOP_K) -> list[dict]:
        """Return the most similar chunks, including normalized similarity scores."""
        if not self.is_ready:
            return []

        query = self._normalize(query_embedding)
        result_count = min(max(1, top_k), len(self.chunks))
        if self.index is not None:
            scores, indices = self.index.search(query, result_count)
            score_row, index_row = scores[0], indices[0]
        else:
            # Exact NumPy fallback for environments without faiss-cpu. It is
            # correct for this small in-memory index, not a scalable ANN store.
            all_scores = (self._embeddings @ query[0]).astype("float32")
            index_row = np.argsort(-all_scores)[:result_count]
            score_row = all_scores[index_row]

        results: list[dict] = []
        for score, index in zip(score_row, index_row):
            if index < 0:
                continue
            result = dict(self.chunks[int(index)])
            result["score"] = float(score)
            results.append(result)
        return results
