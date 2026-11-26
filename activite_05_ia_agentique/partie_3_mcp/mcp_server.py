"""Serveur MCP de démonstration. Deux outils, transport streamable-http, port 24000.

Lancement : uv run python mcp_server.py
Inspecteur : npx @modelcontextprotocol/inspector
URL à donner à l'inspecteur et à n8n : http://127.0.0.1:24000/mcp
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

EMPLOYES = {
    "hassan": {"salaire": 23000, "poste": "Ingenieur"},
    "yassine": {"salaire": 18000, "poste": "Developpeur"},
    "mohamed": {"salaire": 12000, "poste": "Developpeur"},
}

mcp = FastMCP("demo-employes", host="127.0.0.1", port=24000)


@mcp.tool()
def get_employee_info(name: str) -> str:
    """Retourne le poste et le salaire d'un employé : Hassan, Yassine ou Mohamed."""
    fiche = EMPLOYES.get(name.strip().lower())
    if fiche is None:
        return f"Aucun employé nommé {name}."
    return f"{name} : salaire {fiche['salaire']}, poste {fiche['poste']}"


@mcp.tool()
def search(query: str) -> str:
    """Recherche une information sur le web."""
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if os.getenv("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        return str(TavilySearch(max_results=3).invoke({"query": query}))
    try:
        from ddgs import DDGS

        resultats = DDGS().text(query=query, max_results=3)
    except Exception as erreur:
        return f"Recherche indisponible ({erreur})."
    if not resultats:
        return f"Aucun résultat pour {query}."
    return "\n".join(f"{item.get('title', '')} — {item.get('href', '')}" for item in resultats)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
