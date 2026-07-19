"""
mlx_inference.py
----------------
Thin wrapper around Apple MLX for local LLM inference using
`mlx-community/Llama-3.2-1B-Instruct-4bit`.

The model is loaded lazily on the first call to run_llm() so importing this
module (e.g. during CLI startup) is cheap.  If mlx_lm is not installed we fail
with a clear, actionable message instead of a cryptic ImportError.

Public API:
  run_llm(prompt, max_tokens)         -> str
  build_rag_prompt(question, chunks)  -> str
"""

MODEL_NAME = "mlx-community/Llama-3.2-1B-Instruct-4bit"

# Cached (model, tokenizer) tuple, populated on first use.
_model = None
_tokenizer = None


def _load_model():
    """Lazily load the MLX model + tokenizer, caching them for reuse."""
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer
    try:
        from mlx_lm import load
    except ImportError as exc:
        raise RuntimeError(
            "mlx_lm is not installed. Install it with 'pip install mlx-lm'. "
            "Note: MLX only runs on Apple Silicon (M1/M2/M3/M4) Macs."
        ) from exc

    print(f"[llm] loading {MODEL_NAME} (first call may download weights)...")
    _model, _tokenizer = load(MODEL_NAME)
    print("[llm] model ready")
    return _model, _tokenizer


def run_llm(prompt: str, max_tokens: int = 512) -> str:
    """Run a single-turn chat completion and return the generated text."""
    from mlx_lm import generate

    model, tokenizer = _load_model()
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    response = generate(
        model, tokenizer, prompt=formatted, max_tokens=max_tokens, verbose=False
    )
    return response.strip()


def build_rag_prompt(question: str, context_chunks: list[dict]) -> str:
    """Format retrieved chunks + question into a grounded RAG prompt.

    The prompt instructs the model to answer using ONLY the supplied context
    and to cite the source chip and page number for each fact it uses.
    """
    if not context_chunks:
        context_block = "(no relevant context was found)"
    else:
        parts = []
        for i, ch in enumerate(context_chunks, 1):
            src = ch.get("source", "unknown")
            page = ch.get("page", "?")
            text = ch.get("text", "").strip()
            parts.append(f"[Context {i} | source: {src}, page: {page}]\n{text}")
        context_block = "\n\n".join(parts)

    return (
        "You are SiliconSage, an expert assistant for embedded hardware "
        "datasheets. Answer the engineer's question using ONLY the context "
        "below. If the context does not contain the answer, say so clearly and "
        "do not invent specifications. Cite the source chip and page number "
        "(e.g. 'per rp2040 p.42') for each fact you use.\n\n"
        f"=== CONTEXT ===\n{context_block}\n\n"
        f"=== QUESTION ===\n{question}\n\n"
        "=== ANSWER ===\n"
    )


if __name__ == "__main__":
    demo = build_rag_prompt(
        "What is the output voltage range?",
        [{"text": "Vout adjustable 0.4V to 1.675V", "source": "tps62870", "page": 3}],
    )
    print(demo)
