# SiliconSage 🔧🧠

**An Intelligent Embedded Datasheet Assistant** — ask natural-language questions
about real chip datasheets and get grounded, cited answers, running **100%
locally** on Apple Silicon.

SiliconSage is a portfolio project that stitches together five distinct
engineering layers: a **C++ shared library** for fast vector search, a **RAG
pipeline**, an **MCP-style tool server**, a set of **AI agents** with a router,
and a **local LLM** (MLX). One command — `bash run.sh` — downloads real
datasheets, indexes them, and drops you into a chat prompt.

---

## Tech Stack

| Layer            | Technology                                   | Why |
|------------------|----------------------------------------------|-----|
| Vector search    | **C++17** compiled to `.dylib`, called via `ctypes` | Fast cosine top-K, shows C++/Python interop |
| Embeddings       | `sentence-transformers` all-MiniLM-L6-v2 (384-d) | Small, fast, good quality |
| PDF parsing      | **PyMuPDF (fitz)**                            | Reliable text extraction |
| Tool server      | **FastAPI + uvicorn** (MCP-style HTTP tools)  | Clean tool boundary for agents |
| Agents           | Custom `BaseAgent` + keyword **router**       | Datasheet / Register / Compare specialists |
| LLM              | **MLX** `Llama-3.2-1B-Instruct-4bit`          | Fast local inference on Apple Silicon |
| CLI              | **Rich**                                      | Banner, spinner, formatted panels |

---

## Architecture

```
                        ┌──────────────────────────┐
   you (CLI, Rich) ───► │        Router            │
                        │  register / compare /    │
                        │        datasheet         │
                        └───────────┬──────────────┘
                                    │  picks one
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
      DatasheetAgent         RegisterAgent          CompareAgent
              │                     │                     │
              └───────── HTTP POST /tools/* ──────────────┘
                                    ▼
                        ┌──────────────────────────┐
                        │   MCP Server (FastAPI)   │
                        │  search_datasheet        │
                        │  get_register_info       │
                        │  compare_chips           │
                        └───────────┬──────────────┘
                                    ▼ in-process
                        ┌──────────────────────────┐
                        │      RAG Retriever       │
                        │  embed query (MiniLM)    │
                        │  ctypes ─► C++ .dylib     │──► cosine top-K
                        └───────────┬──────────────┘
                                    ▼
                        ┌──────────────────────────┐
                        │  MLX LLM (Llama 3.2 1B)  │  grounded answer + cites
                        └──────────────────────────┘

Offline build step:  PDFs ─► PyMuPDF ─► chunks ─► MiniLM ─► .npy + .pkl index
```

---

## Setup & Run

Requirements: an **Apple Silicon Mac** (M1–M4), Python 3.10+, and Xcode
Command Line Tools (`xcode-select --install`) for `clang++`.

```bash
cd silicon-sage
bash run.sh
```

`run.sh` will:
1. check `clang++`,
2. compile `cpp/vector_search.cpp` → `vector_search.dylib`,
3. install Python deps from `requirements.txt`,
4. download 4 real datasheets (TI TPS62870, TI BQ24195, RP2040, ESP32),
5. build the embedding index,
6. launch the chat CLI.

The MLX model weights download automatically on the first LLM call.

### Manual steps (optional)

```bash
cd cpp && make && cd ..        # build the C++ library
python setup/download_data.py  # fetch datasheets
python rag/indexer.py          # build the index
python main.py                 # run the app
```

---

## Demo Commands

Once the prompt appears, try:

```
What is the output voltage range of the TPS62870?          # → DatasheetAgent
Explain the REG00 register bits in the BQ24195             # → RegisterAgent
Compare the RP2040 vs ESP32 GPIO count                     # → CompareAgent
What input voltage does the BQ24195 support?               # → DatasheetAgent
```

Type `exit`, `quit`, or `q` (or press Ctrl+C) to leave.

---

## Project Layout

```
silicon-sage/
├── run.sh                  # one-command launcher
├── main.py                 # starts MCP server + CLI
├── requirements.txt
├── setup/download_data.py  # fetch real datasheets
├── cpp/                    # C++ vector search + Makefile
├── rag/                    # indexer + retriever (ctypes bridge)
├── mcp/server.py           # FastAPI tool server
├── llm/mlx_inference.py    # MLX LLM wrapper
├── agents/                 # base, datasheet, register, compare, router
├── ui/cli.py               # Rich terminal chat
└── data/                   # pdfs/ + index/ (created at runtime)
```
