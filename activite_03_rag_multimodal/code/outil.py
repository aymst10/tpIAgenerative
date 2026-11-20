"""Étape 5 : la recherche multimodale devient un outil d'agent."""

from __future__ import annotations

from langchain.tools import tool

from recherche import formater, rechercher


@tool
def retriever_tool(requete: str, k: int = 4) -> str:
    """Recherche des passages et des figures dans l'article Attention Is All You Need.

    Utilise cet outil pour toute question sur le Transformer, l'attention,
    les auteurs, les équations ou les schémas de l'article.
    """
    return formater(rechercher(texte=requete, k=k))
