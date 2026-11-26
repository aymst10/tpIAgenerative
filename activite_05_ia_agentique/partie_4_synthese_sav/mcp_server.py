"""Serveur MCP documentaire du SAV. Port 25000, outil rag_multimodal.

Lancement : uv run python mcp_server.py
"""

from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_multimodal import rag_multimodal  # noqa: E402

mcp = FastMCP("sav-documentation", host="127.0.0.1", port=25000)
mcp.tool()(rag_multimodal)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
