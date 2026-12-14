"""Reproducible retrieval evaluation on clearly labelled synthetic samples.

This measures whether the expected synthetic document/page is retrieved and
whether the extractive answer contains expected terms. It does not measure
real university-document accuracy or semantic-model quality: the default
hashing backend exists so CI can run without downloading a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings
from src.embeddings import HashingEmbedder
from src.service import DocumentRAGService


def evaluate(data_path: Path) -> dict:
    data = json.loads(data_path.read_text(encoding="utf-8"))
    settings = Settings(
        embedding_backend="hashing",
        chunk_size=120,
        chunk_overlap=20,
        top_k=5,
        min_similarity_score=0.05,
    )
    service = DocumentRAGService(HashingEmbedder(), settings=settings)
    service.ingest_text_documents(data["documents"])

    rows = []
    answerable = [q for q in data["questions"] if q["expected_document"]]
    reciprocal_ranks = []
    hits = {1: 0, 3: 0, 5: 0}
    citation_hits = 0
    term_hits = 0
    term_total = 0

    for item in data["questions"]:
        retrieved = service.retrieve(item["question"], top_k=5)
        result = service.query(item["question"], top_k=5)
        expected_doc = item["expected_document"]
        rank = None
        if expected_doc:
            for position, chunk in enumerate(retrieved, start=1):
                if (
                    chunk["document_name"] == expected_doc
                    and chunk["page_number"] == item["expected_page"]
                ):
                    rank = position
                    break
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            for k in hits:
                if rank and rank <= k:
                    hits[k] += 1
            if any(
                citation["document_name"] == expected_doc
                and citation["page_number"] == item["expected_page"]
                for citation in result["citations"]
            ):
                citation_hits += 1
            answer_lower = result["answer"].lower()
            term_hits += sum(
                term.lower() in answer_lower for term in item["expected_terms"]
            )
            term_total += len(item["expected_terms"])

        rows.append(
            {
                "question": item["question"],
                "expected_document": expected_doc,
                "expected_page": item["expected_page"],
                "retrieved_rank": rank,
                "answer_found": result["answer_found"],
                "answer": result["answer"],
                "top_citations": [
                    f"{c['document_name']} p.{c['page_number']}"
                    for c in result["citations"][:3]
                ],
            }
        )

    count = len(answerable)
    metrics = {
        "dataset": "synthetic sample data in eval/sample_data.json",
        "embedding_backend": "hashing-1024 lexical baseline (not semantic model)",
        "documents": len(data["documents"]),
        "answerable_questions": count,
        "unanswerable_questions": len(data["questions"]) - count,
        "hit_at_1": round(hits[1] / count, 4) if count else 0,
        "hit_at_3": round(hits[3] / count, 4) if count else 0,
        "hit_at_5": round(hits[5] / count, 4) if count else 0,
        "mrr": round(sum(reciprocal_ranks) / count, 4) if count else 0,
        "citation_hit_rate": round(citation_hits / count, 4) if count else 0,
        "expected_term_recall_in_answer": (
            round(term_hits / term_total, 4) if term_total else 0
        ),
    }
    return {"metrics": metrics, "rows": rows, "notice": data["notice"]}


def write_markdown(report: dict, path: Path) -> None:
    metrics = report["metrics"]
    lines = [
        "# Sample retrieval evaluation",
        "",
        f"> {report['notice']}",
        "",
        f"- Backend: {metrics['embedding_backend']}",
        f"- Documents: {metrics['documents']}",
        f"- Answerable questions: {metrics['answerable_questions']}",
        f"- Unanswerable questions: {metrics['unanswerable_questions']}",
        f"- Hit@1: {metrics['hit_at_1']:.4f}",
        f"- Hit@3: {metrics['hit_at_3']:.4f}",
        f"- Hit@5: {metrics['hit_at_5']:.4f}",
        f"- MRR: {metrics['mrr']:.4f}",
        f"- Citation hit rate: {metrics['citation_hit_rate']:.4f}",
        "- Expected-term recall in extractive answer: "
        f"{metrics['expected_term_recall_in_answer']:.4f}",
        "",
        "These numbers only verify the sample pipeline end to end. They are not "
        "a claim about accuracy on real university PDFs.",
        "",
        "| Question | Expected | Rank | Answer found |",
        "|---|---|---:|---|",
    ]
    for row in report["rows"]:
        expected = (
            f"{row['expected_document']} p.{row['expected_page']}"
            if row["expected_document"]
            else "none (unanswerable)"
        )
        lines.append(
            f"| {row['question']} | {expected} | {row['retrieved_rank'] or '-'} | "
            f"{row['answer_found']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "eval" / "sample_data.json")
    parser.add_argument("--json-out", type=Path, default=ROOT / "eval" / "results.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "eval" / "results.md")
    args = parser.parse_args()
    report = evaluate(args.data)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, args.md_out)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
