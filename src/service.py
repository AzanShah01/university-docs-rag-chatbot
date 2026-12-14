"""Framework-independent document RAG service.

Streamlit keeps its original session flow. FastAPI and the evaluation script
use this service so ingestion, indexing, status, and cited answers share one
tested code path instead of being reimplemented per interface.
"""

from __future__ import annotations

import io
import logging
import threading
from collections import Counter
from typing import BinaryIO

from src.config import Settings
from src.pdf_loader import extract_pdf_pages, is_low_value_text
from src.rag_pipeline import RAGPipeline
from src.text_splitter import split_documents

logger = logging.getLogger(__name__)


class DocumentRAGService:
    """In-memory, single-process RAG index.

    This is intentionally not a multi-user production store: restarting the
    process clears the index and concurrent writers are serialized with a
    lock rather than handled by a database.
    """

    def __init__(self, embedder, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.pipeline = RAGPipeline(embedder)
        self._lock = threading.RLock()
        self._documents: Counter[str] = Counter()
        self._page_count = 0
        self._warnings: list[str] = []

    @property
    def is_ready(self) -> bool:
        return self.pipeline.is_ready

    def status(self) -> dict:
        with self._lock:
            return {
                "ready": self.is_ready,
                "documents": sorted(self._documents),
                "document_count": len(self._documents),
                "page_count": self._page_count,
                "chunk_count": self.pipeline.chunk_count,
                "embedding_backend": self.settings.embedding_backend,
                "embedding_model": (
                    "hashing-1024 (test/eval baseline)"
                    if self.settings.embedding_backend == "hashing"
                    else self.settings.embedding_model
                ),
                "warnings": list(self._warnings),
            }

    def clear(self) -> dict:
        with self._lock:
            embedder = self.pipeline.model
            self.pipeline = RAGPipeline(embedder)
            self._documents.clear()
            self._page_count = 0
            self._warnings = []
            return self.status()

    def _index_pages(self, pages: list[dict], warnings: list[str]) -> dict:
        if not pages:
            raise ValueError(
                "No readable text was found. Scanned/image-only PDFs need OCR, "
                "which this project does not include."
            )
        chunks = split_documents(
            pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("The extracted text could not be split into usable chunks.")
        self.pipeline.index_chunks(chunks)
        self._documents = Counter(page["document_name"] for page in pages)
        self._page_count = len(pages)
        self._warnings = list(warnings)
        logger.info(
            "Indexed %s pages into %s chunks from %s documents",
            self._page_count,
            len(chunks),
            len(self._documents),
        )
        return self.status()

    def ingest_pdfs(self, files: list[tuple[str, bytes]]) -> dict:
        """Replace the current index with the supplied PDF files."""
        if not files:
            raise ValueError("At least one PDF file is required.")
        pages: list[dict] = []
        warnings: list[str] = []
        for filename, content in files:
            if not filename.lower().endswith(".pdf"):
                raise ValueError(f"{filename} is not a PDF file.")
            if not content:
                raise ValueError(f"{filename} is empty.")
            stream: BinaryIO = io.BytesIO(content)
            stream.name = filename  # type: ignore[attr-defined]
            file_pages, file_warnings = extract_pdf_pages(stream)
            pages.extend(file_pages)
            warnings.extend(file_warnings)
        with self._lock:
            return self._index_pages(pages, warnings)

    def ingest_text_documents(self, documents: list[dict]) -> dict:
        """Replace the index with plain-text documents.

        This exists for tests, demos, and the labelled sample evaluation. The
        public product path remains PDF upload.
        """
        if not documents:
            raise ValueError("At least one text document is required.")
        pages: list[dict] = []
        for document in documents:
            name = str(document.get("name", "")).strip()
            text = str(document.get("text", "")).strip()
            if not name or not text:
                raise ValueError("Each text document needs a non-empty name and text.")
            page_number = int(document.get("page_number", 1))
            if page_number < 1:
                raise ValueError("page_number must be at least 1.")
            pages.append(
                {
                    "text": text,
                    "document_name": name,
                    "page_number": page_number,
                    "low_value": is_low_value_text(text),
                }
            )
        with self._lock:
            return self._index_pages(pages, [])

    def query(
        self,
        question: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> dict:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question must not be empty.")
        with self._lock:
            if not self.is_ready:
                raise RuntimeError("No documents have been indexed yet.")
            result = self.pipeline.answer_question(
                clean_question,
                top_k=top_k or self.settings.top_k,
                min_similarity=(
                    self.settings.min_similarity_score
                    if min_similarity is None
                    else min_similarity
                ),
            )
        return {
            "question": result["question"],
            "answer": result["answer"],
            "answer_found": result["answer_found"],
            "structure_only": result["structure_only"],
            "confidence": result["confidence"],
            "confidence_score": round(float(result["confidence_score"]), 6),
            "guidance": result["guidance"],
            "citations": [
                {
                    "document_name": source["document_name"],
                    "page_number": source["page_number"],
                    "section_title": source.get("section_title", ""),
                    "chunk_id": source["chunk_id"],
                    "similarity_score": round(float(source.get("score", 0.0)), 6),
                    "combined_score": round(
                        float(source.get("combined_score", source.get("score", 0.0))), 6
                    ),
                    "excerpt": source["text"][:1200],
                }
                for source in result["sources"]
            ],
        }

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        """Expose ranked chunks for evaluation without answer extraction."""
        with self._lock:
            if not self.is_ready:
                raise RuntimeError("No documents have been indexed yet.")
            return self.pipeline.retrieve(question.strip(), top_k=top_k)
