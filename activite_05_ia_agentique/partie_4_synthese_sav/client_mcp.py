"""Client du serveur documentaire. SAV_MCP vaut local, mcp ou auto."""

from __future__ import annotations

import asyncio
import os

from langchain_mcp_adapters.client import MultiServerMCPClient

from rag_multimodal import chercher

URL = "http://127.0.0.1:25000/mcp"


async def outils_distants():
    client = MultiServerMCPClient({
        "documentation": {"transport": "streamable_http", "url": URL},
    })
    return await client.get_tools()


def consulter_documentation(requete: str) -> str:
    mode = os.getenv("SAV_MCP", "local").lower()
    if mode == "local":
        return chercher(requete)
    try:
        outils = asyncio.run(outils_distants())
        outil = next(item for item in outils if item.name == "rag_multimodal")
        return str(outil.invoke({"requete": requete}))
    except Exception:
        if mode == "auto":
            return chercher(requete)
        raise
