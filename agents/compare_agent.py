"""
compare_agent.py
----------------
Specialised agent for comparison questions such as
"Compare the tps62870 vs bq24195 input voltage range".

It extracts two chip names from the question, calls the MCP compare_chips tool
to gather context from both datasheets, then asks the LLM to produce a
side-by-side comparison.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.base_agent import BaseAgent
from llm.mlx_inference import run_llm
from rag import retriever

KNOWN_CHIPS = retriever.loaded_chips()


def _extract_chips(question: str) -> tuple[str, str]:
    """Return the first two known chips mentioned in the question."""
    q = question.lower()
    found = []
    for chip in KNOWN_CHIPS:
        base = chip.split("_")[0]
        if chip.lower() in q or base.lower() in q:
            found.append(chip)
    # Pad with the first indexed chips if fewer than two were named.
    while len(found) < 2 and KNOWN_CHIPS:
        for chip in KNOWN_CHIPS:
            if chip not in found:
                found.append(chip)
                break
    return (found[0], found[1]) if len(found) >= 2 else ("", "")


def _format_context(chip_block: dict) -> str:
    lines = []
    for ch in chip_block.get("chunks", []):
        lines.append(f"(p.{ch['page']}) {ch['text']}")
    return "\n".join(lines) if lines else "(no context found)"


class CompareAgent(BaseAgent):
    """Produces a side-by-side comparison of two chips on a parameter."""

    def answer(self, question: str) -> str:
        chip1, chip2 = _extract_chips(question)
        if not chip1 or not chip2:
            return "I need at least two indexed chips to compare."

        result = self.call_tool(
            "compare_chips",
            {"chip1": chip1, "chip2": chip2, "parameter": question},
        )
        b1 = result["chip1"]
        b2 = result["chip2"]

        prompt = (
            "You are SiliconSage. Compare the two chips below using ONLY the "
            "provided context. Produce a clear side-by-side comparison and cite "
            "chip + page for each fact. If a value is missing, say so.\n\n"
            f"=== {b1['name']} CONTEXT ===\n{_format_context(b1)}\n\n"
            f"=== {b2['name']} CONTEXT ===\n{_format_context(b2)}\n\n"
            f"=== QUESTION ===\n{question}\n\n=== COMPARISON ===\n"
        )
        answer = run_llm(prompt)
        return f"[comparing {chip1} vs {chip2}]\n{answer}"
