import io

import fitz
import numpy as np
import pytest

from src.config import Settings
from src.embeddings import HashingEmbedder
from src.pdf_loader import extract_pdf_pages
from src.service import DocumentRAGService
from src.text_splitter import split_documents
from src.vector_store import FAISSVectorStore


def make_service() -> DocumentRAGService:
    settings = Settings(
        embedding_backend="hashing",
        chunk_size=80,
        chunk_overlap=10,
        top_k=3,
        min_similarity_score=0.05,
    )
    return DocumentRAGService(HashingEmbedder(), settings=settings)


def test_split_documents_preserves_page_metadata_and_overlap_validation():
    pages = [
        {
            "text": " ".join(f"word{i}" for i in range(30)),
            "document_name": "sample.pdf",
            "page_number": 7,
            "low_value": False,
        }
    ]
    chunks = split_documents(pages, chunk_size=12, chunk_overlap=3)
    assert len(chunks) >= 3
    assert all(chunk["document_name"] == "sample.pdf" for chunk in chunks)
    assert all(chunk["page_number"] == 7 for chunk in chunks)
    with pytest.raises(ValueError):
        split_documents(pages, chunk_size=10, chunk_overlap=10)


def test_vector_store_ranks_closest_embedding_first():
    store = FAISSVectorStore()
    chunks = [
        {"chunk_id": "chunk-1", "text": "attendance"},
        {"chunk_id": "chunk-2", "text": "library"},
    ]
    store.add(np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32"), chunks)
    results = store.search(np.array([[0.9, 0.1]], dtype="float32"), top_k=2)
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["score"] > results[1]["score"]


def test_pdf_extraction_reads_text_and_page_number():
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Scholarship applicants need a transcript.")
    pdf_bytes = document.tobytes()
    document.close()

    stream = io.BytesIO(pdf_bytes)
    stream.name = "sample.pdf"
    pages, warnings = extract_pdf_pages(stream)
    assert warnings == []
    assert pages[0]["page_number"] == 1
    assert "transcript" in pages[0]["text"]


def test_service_query_returns_cited_extractive_answer():
    service = make_service()
    status = service.ingest_text_documents(
        [
            {
                "name": "attendance.pdf",
                "page_number": 2,
                "text": (
                    "Attendance Policy. Students must maintain at least seventy "
                    "five percent attendance in each course. Students below the "
                    "threshold may be barred from the final examination."
                ),
            },
            {
                "name": "library.pdf",
                "page_number": 1,
                "text": (
                    "Library Guide. Undergraduate students may borrow three books "
                    "for fourteen days and renew a book once."
                ),
            },
        ]
    )
    assert status["ready"] is True
    result = service.query("What attendance percentage is required?")
    assert result["answer_found"] is True
    assert "seventy five percent" in result["answer"]
    assert result["citations"][0]["document_name"] == "attendance.pdf"
    assert result["citations"][0]["page_number"] == 2


def test_service_rejects_empty_question_and_unindexed_query():
    service = make_service()
    with pytest.raises(RuntimeError):
        service.query("What is the attendance rule?")
    service.ingest_text_documents(
        [{"name": "a.pdf", "text": "Attendance requires seventy five percent."}]
    )
    with pytest.raises(ValueError):
        service.query("   ")
