import io

import fitz
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.embeddings import HashingEmbedder
from src.service import DocumentRAGService


def make_client() -> TestClient:
    settings = Settings(
        embedding_backend="hashing",
        chunk_size=80,
        chunk_overlap=10,
        top_k=3,
        min_similarity_score=0.05,
        max_upload_mb=1,
    )
    service = DocumentRAGService(HashingEmbedder(), settings=settings)
    return TestClient(create_app(service))


def test_health_status_and_query_before_ingest():
    client = make_client()
    assert client.get("/health").json() == {"status": "ok", "ready": False}
    assert client.get("/status").json()["chunk_count"] == 0
    response = client.post("/query", json={"question": "Attendance rule?"})
    assert response.status_code == 409


def test_text_ingest_then_cited_query_and_validation():
    client = make_client()
    response = client.post(
        "/documents/text",
        json={
            "documents": [
                {
                    "name": "scholarship.pdf",
                    "page_number": 5,
                    "text": (
                        "Scholarship Eligibility. Applicants need a minimum CGPA "
                        "of 3.00 and must submit a transcript and income certificate."
                    ),
                }
            ]
        },
    )
    assert response.status_code == 200
    assert response.json()["ready"] is True

    query = client.post(
        "/query",
        json={"question": "What CGPA is required for scholarship eligibility?"},
    )
    assert query.status_code == 200
    body = query.json()
    assert body["answer_found"] is True
    assert "3.00" in body["answer"]
    assert body["citations"][0]["document_name"] == "scholarship.pdf"
    assert body["citations"][0]["page_number"] == 5

    invalid = client.post("/query", json={"question": "", "top_k": 99})
    assert invalid.status_code == 422


def test_pdf_upload_ingest_and_non_pdf_rejection():
    client = make_client()
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Library students may borrow three books for fourteen days.")
    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/documents",
        files=[("files", ("library.pdf", io.BytesIO(pdf_bytes), "application/pdf"))],
    )
    assert response.status_code == 200
    assert response.json()["documents"] == ["library.pdf"]

    rejected = client.post(
        "/documents",
        files=[("files", ("notes.txt", io.BytesIO(b"hello"), "text/plain"))],
    )
    assert rejected.status_code == 415
