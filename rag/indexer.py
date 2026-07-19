"""
indexer.py
----------
Builds the RAG search index from the downloaded datasheets.

For every PDF in data/pdfs/ this script:
  1. Extracts text page-by-page with PyMuPDF (fitz).
  2. Splits the text into ~400-word chunks with 50-word overlap.
  3. Embeds each chunk with the sentence-transformers model all-MiniLM-L6-v2
     (384-dimensional embeddings, small and fast).
  4. Saves two files per datasheet in data/index/:
       {pdfname}_chunks.pkl      -> list[{text, source, page}]
       {pdfname}_embeddings.npy  -> float32 array (n_chunks, 384)

If both index files already exist for a PDF it is skipped, so re-running is
cheap.  Run this after setup/download_data.py.
"""

import os
import pickle

import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(PROJECT_ROOT, "data", "pdfs")
INDEX_DIR = os.path.join(PROJECT_ROOT, "data", "index")

CHUNK_WORDS = 400   # target words per chunk
OVERLAP_WORDS = 50  # overlap between consecutive chunks
MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_page_text(text: str, source: str, page: int) -> list[dict]:
    """Split one page's text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        window = words[start : start + CHUNK_WORDS]
        if not window:
            break
        chunks.append(
            {"text": " ".join(window), "source": source, "page": page}
        )
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def index_pdf(pdf_path: str, model: SentenceTransformer) -> None:
    """Extract, chunk, embed and persist a single PDF."""
    name = os.path.splitext(os.path.basename(pdf_path))[0]
    chunks_path = os.path.join(INDEX_DIR, f"{name}_chunks.pkl")
    emb_path = os.path.join(INDEX_DIR, f"{name}_embeddings.npy")

    if os.path.exists(chunks_path) and os.path.exists(emb_path):
        print(f"  [skip] {name} already indexed")
        return

    print(f"  [index] {name} ...")
    doc = fitz.open(pdf_path)
    all_chunks: list[dict] = []
    for page_num in range(len(doc)):
        page_text = doc[page_num].get_text()
        # PyMuPDF pages are 0-based; store human-friendly 1-based page numbers.
        all_chunks.extend(chunk_page_text(page_text, name, page_num + 1))
    doc.close()

    if not all_chunks:
        print(f"  [warn] no extractable text in {name}, skipping")
        return

    texts = [c["text"] for c in all_chunks]
    print(f"          {len(texts)} chunks -> embedding")
    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True
    ).astype(np.float32)

    with open(chunks_path, "wb") as fh:
        pickle.dump(all_chunks, fh)
    np.save(emb_path, embeddings)
    print(f"          saved {len(texts)} chunks + embeddings for {name}")


def main() -> None:
    os.makedirs(INDEX_DIR, exist_ok=True)
    pdfs = sorted(
        os.path.join(PDF_DIR, f)
        for f in os.listdir(PDF_DIR)
        if f.lower().endswith(".pdf")
    ) if os.path.isdir(PDF_DIR) else []

    if not pdfs:
        print("No PDFs found in data/pdfs/. Run setup/download_data.py first.")
        return

    print(f"Loading embedding model '{MODEL_NAME}' ...")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Indexing {len(pdfs)} datasheet(s):")
    for pdf in pdfs:
        index_pdf(pdf, model)
    print("Indexing complete.")


if __name__ == "__main__":
    main()
