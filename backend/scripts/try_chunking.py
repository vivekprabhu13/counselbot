from langchain_core.documents import Document
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

PDF_PATH = "data/veridian_legal_dataset/documents/litigation/Court_Filing_and_Limitation_Guide.pdf"

tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")  # match the embedder
dl_doc = DocumentConverter().convert(PDF_PATH).document
chunker = HybridChunker(tokenizer=tok, max_tokens=256, merge_peers=True)

pdf_docs = [
    Document(page_content=chunker.contextualize(chunk=c), metadata={"source": "Settlement_Authority_Matrix.pdf"})
    for c in chunker.chunk(dl_doc=dl_doc)
]

def get_chunk_type(labels: list[str]) -> str:
    """Pick one chunk_type from all the item labels inside a chunk."""
    if "table" in labels:
        return "table"
    if "code" in labels:
        return "code"
    if labels and all(l in ("section_header", "title") for l in labels):
        return "heading"
    return "text"


for i, c in enumerate(chunker.chunk(dl_doc=dl_doc)):
    headings = c.meta.headings or []
    section_title = headings[-1] if headings else "(no heading)"
    labels = [str(item.label.value) for item in c.meta.doc_items]

    print(f"--- chunk {i} ---")
    print("section_title:", section_title)
    print("labels       :", labels)
    print("chunk_type   :", get_chunk_type(labels))
    print(chunker.contextualize(chunk=c)[:150], "...")
