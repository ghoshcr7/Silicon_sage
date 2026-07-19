"""
register_agent.py
-----------------
Specialised agent for register-level questions such as
"What are the bits of the POWER_CTL register in the tps62870?".

It uses simple string parsing to guess the chip and register name from the
question, calls the MCP get_register_info tool, then asks the LLM to explain
the retrieved register documentation clearly.
"""

import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.base_agent import BaseAgent
from llm.mlx_inference import build_rag_prompt, run_llm
from rag import retriever

# Known chip names/aliases we can match against.
KNOWN_CHIPS = retriever.loaded_chips()


def _extract_chip(question: str) -> str:
    """Find a known chip name mentioned in the question (loose match)."""
    q = question.lower()
    for chip in KNOWN_CHIPS:
        # Match on the full index name or its first token (e.g. "esp32").
        base = chip.split("_")[0]
        if chip.lower() in q or base.lower() in q:
            return chip
    # Fall back to the first indexed chip so we still return something useful.
    return KNOWN_CHIPS[0] if KNOWN_CHIPS else ""


def _extract_register(question: str) -> str:
    """Guess the register name — typically an ALL_CAPS/underscore token."""
    # Look for tokens that look like register names: CAPS, digits, underscores.
    candidates = re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", question)
    if candidates:
        return candidates[0]
    # Otherwise grab the word after "register".
    m = re.search(r"register\s+(\w+)", question, re.IGNORECASE)
    if m:
        return m.group(1)
    return question  # last resort: use the whole question as the search term


class RegisterAgent(BaseAgent):
    """Explains register/bit-field details for a specific chip."""

    def answer(self, question: str) -> str:
        chip = _extract_chip(question)
        register = _extract_register(question)
        if not chip:
            return "I don't have any datasheets indexed to look up registers."

        result = self.call_tool(
            "get_register_info", {"chip": chip, "register": register}
        )
        chunks = result.get("chunks", [])
        if not chunks:
            return (
                f"I couldn't find register '{register}' details in {chip}'s "
                "datasheet."
            )

        focused = (
            f"Explain the register '{register}' in the {chip} datasheet, "
            f"including its purpose and bit fields. Original question: {question}"
        )
        prompt = build_rag_prompt(focused, chunks)
        answer = run_llm(prompt)
        refs = sorted({f"{c['source']} (p.{c['page']})" for c in chunks})
        return (
            f"[chip={chip}, register={register}]\n{answer}\n\n"
            f"Sources: {', '.join(refs)}"
        )
