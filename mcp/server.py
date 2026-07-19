"""
server.py — SiliconSage MCP tool server
----------------------------------------
A lightweight FastAPI server that exposes the RAG retriever as three "tools"
over plain HTTP POST endpoints (a pragmatic stand-in for the full MCP wire
protocol).  Agents call these endpoints via httpx.

Endpoints:
  POST /tools/search_datasheet   {query, top_k}          -> {chunks: [...]}
  POST /tools/get_register_info  {chip, register}        -> {chunks: [...]}
  POST /tools/compare_chips      {chip1, chip2, parameter}-> {chip1, chip2}
  GET  /health                                           -> {"status": "ok"}

The retriever is imported and called directly (in-process) — the server does
NOT make HTTP calls to itself.
"""

import os
import sys

# Make the project root importable so we can `import rag.retriever`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from rag import retriever

app = FastAPI(title="SiliconSage MCP Server")


# --- Request body schemas --------------------------------------------------
class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class RegisterRequest(BaseModel):
    chip: str
    register: str


class CompareRequest(BaseModel):
    chip1: str
    chip2: str
    parameter: str


# --- Endpoints -------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Liveness probe used by main.py to know when the server is ready."""
    return {"status": "ok"}


@app.post("/tools/search_datasheet")
def search_datasheet(req: SearchRequest) -> dict:
    """Semantic search across all indexed datasheets."""
    chunks = retriever.retrieve(req.query, top_k=req.top_k)
    return {"chunks": chunks}


@app.post("/tools/get_register_info")
def get_register_info(req: RegisterRequest) -> dict:
    """Search a single chip for information about a named register."""
    query = f"{req.register} register bit fields description"
    chunks = retriever.retrieve_from_chip(req.chip, query, top_k=5)
    return {"chip": req.chip, "register": req.register, "chunks": chunks}


@app.post("/tools/compare_chips")
def compare_chips(req: CompareRequest) -> dict:
    """Retrieve context about `parameter` from two different chips."""
    c1 = retriever.retrieve_from_chip(req.chip1, req.parameter, top_k=4)
    c2 = retriever.retrieve_from_chip(req.chip2, req.parameter, top_k=4)
    return {
        "parameter": req.parameter,
        "chip1": {"name": req.chip1, "chunks": c1},
        "chip2": {"name": req.chip2, "chunks": c2},
    }


@app.get("/tools/list_chips")
def list_chips() -> dict:
    """Convenience endpoint returning the indexed chip names."""
    return {"chips": retriever.loaded_chips()}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
