"""
base_agent.py
-------------
Common base class for all SiliconSage agents.  Handles talking to the MCP
tool server over HTTP; subclasses implement the domain-specific `answer()`.
"""

import httpx


class BaseAgent:
    """Base agent that can call MCP tools over HTTP."""

    def __init__(self, mcp_url: str):
        # e.g. "http://127.0.0.1:8765"
        self.mcp_url = mcp_url.rstrip("/")

    def call_tool(self, tool_name: str, payload: dict) -> dict:
        """POST to /tools/{tool_name} on the MCP server and return the JSON."""
        url = f"{self.mcp_url}/tools/{tool_name}"
        resp = httpx.post(url, json=payload, timeout=60.0)
        resp.raise_for_status()
        return resp.json()

    def answer(self, question: str) -> str:
        """Answer a user question. Subclasses must override this."""
        raise NotImplementedError("Subclasses must implement answer()")
