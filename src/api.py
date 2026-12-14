"""FastAPI service for the University Docs RAG Chatbot.

Run locally:
    uvicorn src.api:app --host 127.0.0.1 --port 8000

The index is in memory and single-process by design. This API demonstrates a
tested backend boundary; it is not yet a multi-user production deployment.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import Settings
from src.embeddings import build_embedder
from src.service import DocumentRAGService

logger = logging.getLogger(__name__)


class TextDocument(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1, max_length=200_000)
    page_number: int = Field(default=1, ge=1)


class TextIngestRequest(BaseModel):
    documents: list[TextDocument] = Field(min_length=1, max_length=50)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)


def create_app(service: DocumentRAGService | None = None) -> FastAPI:
    settings = service.settings if service else Settings.from_env()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))
    rag_service = service or DocumentRAGService(
        build_embedder(settings.embedding_backend, settings.embedding_model),
        settings=settings,
    )

    app = FastAPI(
        title="University Docs RAG API",
        version="0.2.0",
        description=(
            "Local, extractive RAG over uploaded university PDFs. "
            "Answers include document/page citations; no paid LLM API is used."
        ),
    )
    app.state.rag_service = rag_service

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "ready": rag_service.is_ready}

    @app.get("/status")
    def status() -> dict:
        return rag_service.status()

    @app.post("/documents")
    async def ingest_documents(
        files: Annotated[list[UploadFile], File()],
    ) -> dict:
        if not files:
            raise HTTPException(status_code=422, detail="At least one PDF is required.")
        if len(files) > settings.max_files_per_request:
            raise HTTPException(
                status_code=413,
                detail=f"At most {settings.max_files_per_request} files per request.",
            )
        max_bytes = settings.max_upload_mb * 1024 * 1024
        payload: list[tuple[str, bytes]] = []
        for upload in files:
            filename = upload.filename or "uploaded_document.pdf"
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=415, detail=f"{filename} is not a PDF.")
            content = await upload.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"{filename} exceeds {settings.max_upload_mb} MB.",
                )
            payload.append((filename, content))
        try:
            return rag_service.ingest_pdfs(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/documents/text")
    def ingest_text_documents(request: TextIngestRequest) -> dict:
        """Ingest labelled text for demos/tests; PDF upload is the product path."""
        try:
            return rag_service.ingest_text_documents(
                [document.model_dump() for document in request.documents]
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/query")
    def query(request: QueryRequest) -> dict:
        try:
            return rag_service.query(
                request.question,
                top_k=request.top_k,
                min_similarity=request.min_similarity,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/index")
    def clear_index() -> dict:
        return rag_service.clear()

    return app


def __getattr__(name: str):
    """Create the default app lazily so importing create_app in tests is cheap."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
