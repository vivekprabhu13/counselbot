import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# ---------------------------------------------------------------------------
# Settings. These must match what ingest.py used, or searches will fail.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]            # the counselbot folder
load_dotenv(ROOT / ".env")
QDRANT_PATH = ROOT / os.environ.get("QDRANT_PATH", "qdrant_data")
COLLECTION_NAME = "counselbot"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 10     # how many chunks hybrid search fetches
TOP_N = 3           # how many survive reranking and reach the LLM
MIN_SCORE = -6.0     # chunks scoring below this count as "not relevant"

# ---------------------------------------------------------------------------
# Layer 1 of the access model: which document collections each role may use.
# ---------------------------------------------------------------------------
ALL_COLLECTIONS = ["general", "contracts", "litigation", "compliance", "ip"]
ROLE_COLLECTIONS = {
    "general_counsel": ALL_COLLECTIONS,
    "corporate_counsel": ["contracts", "ip", "general"],
    "litigation_counsel": ["litigation", "ip", "general"],
    "compliance_officer": ["compliance", "general"],
    "paralegal": ["contracts", "general"],
}


# ---------------------------------------------------------------------------
# The access filter. Qdrant applies it while searching, so a restricted chunk
# is never returned to this application at all.
# ---------------------------------------------------------------------------
def build_access_filter(role: str, matters: list[str]) -> Filter:
    """Build the Qdrant filter for visible(chunk, user): collection AND role AND matter."""
    if role not in ROLE_COLLECTIONS:
        # Fail closed: an unknown role must never fall back to "no filter".
        raise ValueError(f"Unknown role: {role}")

    # Condition 1: the chunk's collection is one this role may use.
    conditions = [
        FieldCondition(
            key="metadata.collection",
            match=MatchAny(any=ROLE_COLLECTIONS[role]),
        ),
        # Condition 2: the role appears in the chunk's access_roles list.
        # (MatchValue on a list field matches if the list contains the value.)
        FieldCondition(
            key="metadata.access_roles",
            match=MatchValue(value=role),
        ),
    ]

    # Condition 3: matter wall. "*" means all matters, so no restriction at all.
    # Everyone else may see NONE plus the matters on their own list.
    if "*" not in matters:
        conditions.append(
            FieldCondition(
                key="metadata.matter_id",
                match=MatchAny(any=["NONE", *matters]),
            )
        )

    return Filter(must=conditions)


# ---------------------------------------------------------------------------
# Open the saved index once and reuse it. Local Qdrant allows one open
# connection per folder, so never create this twice in one process.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_store() -> QdrantVectorStore:
    dense = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    sparse = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore.from_existing_collection(
        embedding=dense,
        sparse_embedding=sparse,
        collection_name=COLLECTION_NAME,
        path=str(QDRANT_PATH),
        retrieval_mode=RetrievalMode.HYBRID,
    )


# ---------------------------------------------------------------------------
# Hybrid search (dense + BM25, fused with RRF) under this user's filter.
# Role and matters come from the verified token, never from the question.
# ---------------------------------------------------------------------------
def retrieve(question: str, role: str, matters: list[str], k: int = 10) -> list[Document]:
    access_filter = build_access_filter(role, matters)
    return get_store().similarity_search(question, k=k, filter=access_filter)

# ---------------------------------------------------------------------------
# Cross-encoder reranker. Also loaded once and reused.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_cross_encoder() -> HuggingFaceCrossEncoder:
    return HuggingFaceCrossEncoder(model_name=RERANK_MODEL)


# ---------------------------------------------------------------------------
# Rerank: the cross-encoder reads the question and each chunk TOGETHER and
# gives a relevance score. Returns [(doc, score), ...] with the best first.
# ---------------------------------------------------------------------------
def rerank(question: str, docs: list[Document], top_n: int = TOP_N) -> list[tuple[Document, float]]:
    if not docs:                                    # the filter may leave nothing
        return []
    pairs = [[question, d.page_content] for d in docs]
    scores = get_cross_encoder().score(pairs)
    ranked = sorted(zip(docs, scores), key=lambda p: p[1], reverse=True)
    return [(d, float(s)) for d, s in ranked[:top_n]]


# ---------------------------------------------------------------------------
# The full pipeline for one user: filtered hybrid search (10), then rerank (3).
# ---------------------------------------------------------------------------
def retrieve_and_rerank(question: str, role: str, matters: list[str]) -> list[tuple[Document, float]]:
    candidates = retrieve(question, role, matters, k=CANDIDATES)
    return rerank(question, candidates)


# ---------------------------------------------------------------------------
# Quick manual tests: python backend/app/retrieval.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        ("para.sneha", "paralegal", ["MTR-017"], "What are the settlement approval limits?"),
        ("adv.rao", "corporate_counsel", ["MTR-017"], "Summarise the Falcon due diligence findings"),
        ("adv.nair", "corporate_counsel", ["MTR-031"], "Summarise the Falcon due diligence findings"),
        ("adv.khan", "litigation_counsel", ["MTR-031", "MTR-044"], "Meridian arbitration strategy"),
        ("adv.iyer", "litigation_counsel", ["MTR-044"], "Meridian arbitration strategy"),
        ("gc.sharma", "general_counsel", ["*"], "Meridian arbitration strategy"),
    ]
    for username, role, matters, question in tests:
        print(f"\n=== {username} ({role}) | {question}")
        for d in retrieve(question, role, matters, k=5):
            m = d.metadata
            print(f"  {m['matter_id']:8} {m['source_document']} | {m['section_title']}")