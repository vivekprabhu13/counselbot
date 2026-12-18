import json
from collections import Counter
from pathlib import Path

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from transformers import AutoTokenizer

import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

ROOT = Path(__file__).resolve().parents[2]          # the counselbot folder
DATASET = ROOT / "data" / "veridian_legal_dataset"

load_dotenv(ROOT / ".env")
QDRANT_PATH = ROOT / os.environ.get("QDRANT_PATH", "qdrant_data")
COLLECTION_NAME = "counselbot"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 480                                    # headroom under BGE's 512
LIMIT = None                                        # set to 2 or 3 while testing


def get_chunk_type(labels: list[str]) -> str:
    """Pick one chunk_type from all the item labels inside a chunk."""
    if "table" in labels:
        return "table"
    if "code" in labels:
        return "code"
    if labels and all(l in ("section_header", "title") for l in labels):
        return "heading"
    return "text"


def build_documents(entries, converter, chunker) -> list[Document]:
    """Parse and chunk every manifest entry into LangChain Documents."""
    docs = []
    for entry in entries:
        dl_doc = converter.convert(DATASET / entry["path"]).document
        for c in chunker.chunk(dl_doc=dl_doc):
            headings = c.meta.headings or []
            labels = [str(item.label.value) for item in c.meta.doc_items]
            docs.append(Document(
                page_content=chunker.contextualize(chunk=c),   # heading + body
                metadata={
                    "source_document": entry["source_document"],
                    "collection": entry["collection"],
                    "access_roles": entry["access_roles"],
                    "matter_id": entry["matter_id"],
                    "section_title": headings[-1] if headings else "(no heading)",
                    "chunk_type": get_chunk_type(labels),
                },
            ))
        print(f"  parsed {entry['source_document']}")
    return docs

def index_documents(docs: list[Document]) -> QdrantVectorStore:
    """Store dense + BM25 sparse vectors for every chunk in one Qdrant collection."""
    dense = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    sparse = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore.from_documents(
        documents=docs,
        embedding=dense,
        sparse_embedding=sparse,
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
        force_recreate=True,       # re-running replaces the collection, no duplicates
    )

if __name__ == "__main__":
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest[:LIMIT] if LIMIT else manifest

    tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    converter = DocumentConverter()
    chunker = HybridChunker(tokenizer=tok, max_tokens=MAX_TOKENS, merge_peers=True)

    docs = build_documents(entries, converter, chunker)

    token_counts = [len(tok.encode(d.page_content)) for d in docs]
    print(f"\n{len(docs)} chunks from {len(entries)} documents")
    print("chunk types:", dict(Counter(d.metadata["chunk_type"] for d in docs)))
    print("largest chunk (tokens):", max(token_counts))
    print("chunks over 512 tokens:", sum(t > 512 for t in token_counts))
    print("per matter:", dict(Counter(d.metadata["matter_id"] for d in docs)))
    print("\nsample metadata:", docs[0].metadata)

    table_sections = Counter(
    (d.metadata["source_document"], d.metadata["section_title"])
    for d in docs
    if d.metadata["chunk_type"] == "table"
     )

    print("\ntables split across chunks:")
    for (source, section), n in table_sections.items():
        if n > 1:
            print(n, source, "|", section)
            
    store = index_documents(docs)
    points, _ = store.client.scroll(COLLECTION_NAME, limit=1, with_payload=True)
    print(f"\nindexed {store.client.count(COLLECTION_NAME).count} points")
    print("one stored payload:", points[0].payload)