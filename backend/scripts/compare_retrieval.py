"""Compare dense-only, hybrid and hybrid + rerank."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the backend folder

from app.retrieval import (COLLECTION_NAME, build_access_filter, get_store,
                           rerank, retrieve)

ROLE, MATTERS = "general_counsel", ["*"]     # sees everything, so only ranking differs

QUERIES = [
    "What does Clause 12.1 say?",
    "trademark TM-4851122",
    "patent IN 512345",
    "Section 12A mediation",
    "How quickly must a vendor tell us about a data leak?",
    "What is the settlement approval limit above 10 crore?",
]


def dense_only(question: str, k: int = 3):
    """Search the dense vectors alone, with the same access filter."""
    store = get_store()
    points = store.client.query_points(
        collection_name=COLLECTION_NAME,
        query=store.embeddings.embed_query(question),
        using=store.vector_name,
        query_filter=build_access_filter(ROLE, MATTERS),
        limit=k,
        with_payload=True,
    ).points
    return [p.payload["metadata"] for p in points]


def cell(metadata_list) -> str:
    """Top 3 results as one table cell."""
    return "<br>".join(
        f"{i}. {m['source_document'].rsplit('.', 1)[0]} / {m['section_title']}"
        for i, m in enumerate(metadata_list, 1)
    )


if __name__ == "__main__":
    lines = ["| Query | Dense only | Hybrid | Hybrid + rerank |", "|---|---|---|---|"]
    for q in QUERIES:
        candidates = retrieve(q, ROLE, MATTERS, k=10)
        hybrid = [d.metadata for d in candidates[:3]]
        reranked = [d.metadata for d, _ in rerank(q, candidates, top_n=3)]
        lines.append(f"| {q} | {cell(dense_only(q))} | {cell(hybrid)} | {cell(reranked)} |")

    table = "\n".join(lines)
    out = Path(__file__).resolve().parents[2] / "docs" / "retrieval_comparison.md"
    out.write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nSaved to {out}")