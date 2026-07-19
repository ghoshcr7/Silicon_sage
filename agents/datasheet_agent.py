"""
datasheet_agent.py
------------------
General-purpose Q&A agent.  It runs a semantic search across all datasheets
via the MCP search_datasheet tool, builds a grounded RAG prompt from the
retrieved chunks, asks the local LLM, and appends source references.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.base_agent import BaseAgent
from llm.mlx_inference import build_rag_prompt, run_llm


class DatasheetAgent(BaseAgent):
    """Answers open-ended questions by searching across every datasheet."""

    def answer(self, question: str) -> str:
        result = self.call_tool(
            "search_datasheet", {"query": question, "top_k": 5}
        )
        chunks = result.get("chunks", [])
        if not chunks:
            return "I couldn't find anything relevant in the indexed datasheets."

        prompt = build_rag_prompt(question, chunks)
        answer = run_llm(prompt)

        # Append a compact list of the sources that fed the answer.
        refs = sorted({f"{c['source']} (p.{c['page']})" for c in chunks})
        return f"{answer}\n\nSources: {', '.join(refs)}"
