"""
main.py — SiliconSage entry point
----------------------------------
Ties the whole system together:
  1. Starts the MCP tool server (mcp/server.py) in a subprocess.
  2. Polls GET /health until the server is ready (30s timeout).
  3. Instantiates the three agents pointed at the MCP URL.
  4. Builds the keyword router.
  5. Launches the Rich CLI chat loop.
  6. On exit (or error) terminates the MCP subprocess.
"""

import os
import subprocess
import sys
import time

import httpx

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.compare_agent import CompareAgent
from agents.datasheet_agent import DatasheetAgent
from agents.register_agent import RegisterAgent
from agents.router import route
from rag import retriever
from ui.cli import run_cli

MCP_URL = "http://127.0.0.1:8765"
HEALTH_TIMEOUT = 30  # seconds


def start_mcp_server() -> subprocess.Popen:
    """Launch mcp/server.py as a child process."""
    server_path = os.path.join(PROJECT_ROOT, "mcp", "server.py")
    print("[main] starting MCP server subprocess...")
    return subprocess.Popen(
        [sys.executable, server_path],
        cwd=PROJECT_ROOT,
    )


def wait_for_health(timeout: int = HEALTH_TIMEOUT) -> bool:
    """Poll /health until the server responds ok or we time out."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{MCP_URL}/health", timeout=2.0)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return True
        except Exception:  # noqa: BLE001 - server not up yet, keep polling
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    server = start_mcp_server()
    try:
        if not wait_for_health():
            print("[main] MCP server did not become ready in time. Exiting.")
            return
        print("[main] MCP server is ready.")

        agents = {
            "datasheet": DatasheetAgent(MCP_URL),
            "register": RegisterAgent(MCP_URL),
            "compare": CompareAgent(MCP_URL),
        }
        chips = retriever.loaded_chips()
        run_cli(route, agents, chips)
    finally:
        print("[main] shutting down MCP server...")
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
