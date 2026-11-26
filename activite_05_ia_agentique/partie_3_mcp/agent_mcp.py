"""Agent LangChain branché sur le serveur MCP en streamable-http."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_server import get_employee_info, search  # noqa: E402

URL = "http://127.0.0.1:24000/mcp"


def charger_modele():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "partie_1_langchain"))
    from agents_langchain import creer_modele

    return creer_modele()


async def outils_distants():
    client = MultiServerMCPClient({
        "demo": {"transport": "streamable_http", "url": URL},
    })
    return await client.get_tools()


def agent_distant():
    outils = asyncio.run(outils_distants())
    return create_agent(
        charger_modele(),
        tools=outils,
        system_prompt="Tu utilises les outils MCP pour les employés et la recherche web.",
    )


def poser(question: str) -> str:
    resultat = agent_distant().invoke({"messages": [{"role": "user", "content": question}]})
    return resultat["messages"][-1].content


if __name__ == "__main__":
    print(get_employee_info("Hassan"))
    print(search("ENSET Mohammedia"))
