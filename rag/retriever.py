"""
retriever.py
------------
Query-time side of the RAG pipeline.

On import it:
  * loads every {chip}_chunks.pkl / {chip}_embeddings.npy pair from data/index/
  * loads the compiled C++ shared library (../vector_search.dylib) via ctypes
  * loads the sentence-transformers embedding model

Public API:
  retrieve(query, top_k)               -> top-K chunks across ALL chips
  retrieve_from_chip(chip, query, top_k) -> top-K chunks from ONE chip

Each returned chunk is a dict: {text, source, page, score}.  The heavy cosine
similarity + top-K selection is delegated to the C++ routine cosine_topk.
"""

import ctypes
import os
import pickle

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(PROJECT_ROOT, "data", "index")
DYLIB_PATH = os.path.join(PROJECT_ROOT, "vector_search.dylib")
MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# ---------------------------------------------------------------------------
# Load the C++ shared library and declare the cosine_topk signature so ctypes
# marshals arguments correctly.
# ---------------------------------------------------------------------------
_lib = ctypes.CDLL(DYLIB_PATH)
_lib.cosine_topk.restype = None
_lib.cosine_topk.argtypes = [
    ctypes.POINTER(ctypes.c_float),  # matrix
    ctypes.POINTER(ctypes.c_float),  # query
    ctypes.c_int,                    # n_vectors
    ctypes.c_int,                    # dim
    ctypes.c_int,                    # k
    ctypes.POINTER(ctypes.c_int),    # out_indices
    ctypes.POINTER(ctypes.c_float),  # out_scores
]

# ---------------------------------------------------------------------------
# Load all index files into memory.
#   _chips[name] = {"chunks": [...], "embeddings": np.ndarray (n, 384)}
# ---------------------------------------------------------------------------
_chips: dict[str, dict] = {}


def _load_index() -> None:
    if not os.path.isdir(INDEX_DIR):
        return
    for fname in os.listdir(INDEX_DIR):
        if not fname.endswith("_chunks.pkl"):
            continue
        name = fname[: -len("_chunks.pkl")]
        chunks_path = os.path.join(INDEX_DIR, f"{name}_chunks.pkl")
        emb_path = os.path.join(INDEX_DIR, f"{name}_embeddings.npy")
        if not os.path.exists(emb_path):
            continue
        with open(chunks_path, "rb") as fh:
            chunks = pickle.load(fh)
        # Ensure C-contiguous float32 so ctypes can hand raw pointers to C++.
        embeddings = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
        _chips[name] = {"chunks": chunks, "embeddings": embeddings}


_load_index()

# Lazily-loaded embedding model (shared across queries).
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def loaded_chips() -> list[str]:
    """Return the list of chip/datasheet names currently indexed."""
    return sorted(_chips.keys())


def _embed_query(query: str) -> np.ndarray:
    vec = _get_model().encode([query], convert_to_numpy=True)[0]
    return np.ascontiguousarray(vec, dtype=np.float32)


def _topk_over(embeddings: np.ndarray, chunks: list[dict], query_vec: np.ndarray,
               top_k: int) -> list[dict]:
    """Run the C++ cosine_topk over a single embeddings matrix."""
    n_vectors = embeddings.shape[0]
    if n_vectors == 0:
        return []
    k = min(top_k, n_vectors)
    out_indices = (ctypes.c_int * k)()
    out_scores = (ctypes.c_float * k)()

    _lib.cosine_topk(
        embeddings.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        query_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(n_vectors),
        ctypes.c_int(EMBED_DIM),
        ctypes.c_int(k),
        out_indices,
        out_scores,
    )

    results = []
    for i in range(k):
        idx = out_indices[i]
        if idx < 0:
            continue
        chunk = chunks[idx]
        results.append(
            {
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "score": float(out_scores[i]),
            }
        )
    return results


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve the top-K chunks across every indexed chip."""
    query_vec = _embed_query(query)
    pooled: list[dict] = []
    # Gather top-K per chip, then re-sort the pooled results and cut to top_k.
    for data in _chips.values():
        pooled.extend(
            _topk_over(data["embeddings"], data["chunks"], query_vec, top_k)
        )
    pooled.sort(key=lambda c: c["score"], reverse=True)
    return pooled[:top_k]


def retrieve_from_chip(chip: str, query: str, top_k: int = 5) -> list[dict]:
    """Retrieve the top-K chunks from a single chip (by index name)."""
    query_vec = _embed_query(query)
    # Allow loose matching: user may pass "esp32" for index "esp32_trm".
    match = None
    if chip in _chips:
        match = chip
    else:
        for name in _chips:
            if chip.lower() in name.lower():
                match = name
                break
    if match is None:
        return []
    data = _chips[match]
    return _topk_over(data["embeddings"], data["chunks"], query_vec, top_k)


if __name__ == "__main__":
    # Simple manual smoke test.
    print("Loaded chips:", loaded_chips())
    for hit in retrieve("output voltage range", top_k=3):
        print(f"[{hit['score']:.3f}] {hit['source']} p{hit['page']}: "
              f"{hit['text'][:80]}...")
