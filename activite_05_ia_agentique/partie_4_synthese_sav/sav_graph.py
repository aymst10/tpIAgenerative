"""Orchestrateur SAV : une seule catégorie, le spécialiste rend la main, puis arrêt."""

from __future__ import annotations

import re
from typing import Annotated, Sequence, TypedDict

from langchain.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from client_mcp import consulter_documentation
from outils_garantie import consulter_garantie

SERIE = re.compile(r"[A-Za-z]{2}\d{3}-\d{4}")


class EtatSAV(TypedDict, total=False):
    messages: Annotated[Sequence, add_messages]
    categorie: str
    reponse: str
    trace: list[str]


def question(state: EtatSAV) -> str:
    for message in state["messages"]:
        if isinstance(message, HumanMessage) or getattr(message, "type", "") == "human":
            return message.content
    return ""


def classer(texte: str) -> str:
    bas = texte.lower()
    if any(mot in bas for mot in ("photo", "voyant", "image", "img_")):
        return "documentation"
    if "garantie" in bas or SERIE.search(texte):
        return "garantie"
    return "documentation"


def orchestrateur(state: EtatSAV) -> dict:
    trace = list(state.get("trace") or [])
    trace.append("orchestrateur")
    if state.get("reponse"):
        return {"trace": trace}
    return {"trace": trace, "categorie": classer(question(state))}


def agent_documentaire(state: EtatSAV) -> dict:
    return {
        "reponse": consulter_documentation(question(state)),
        "trace": list(state.get("trace") or []) + ["agent_documentaire"],
    }


def agent_garantie(state: EtatSAV) -> dict:
    trouve = SERIE.search(question(state))
    serie = trouve.group(0) if trouve else ""
    return {
        "reponse": consulter_garantie(serie),
        "trace": list(state.get("trace") or []) + ["agent_garantie"],
    }


def route(state: EtatSAV) -> str:
    if state.get("reponse"):
        return END
    if state.get("categorie") == "garantie":
        return "agent_garantie"
    return "agent_documentaire"


def construire():
    graphe = StateGraph(EtatSAV)
    graphe.add_node("orchestrateur", orchestrateur)
    graphe.add_node("agent_documentaire", agent_documentaire)
    graphe.add_node("agent_garantie", agent_garantie)
    graphe.add_edge(START, "orchestrateur")
    graphe.add_conditional_edges(
        "orchestrateur",
        route,
        {"agent_garantie": "agent_garantie", "agent_documentaire": "agent_documentaire", END: END},
    )
    graphe.add_edge("agent_documentaire", "orchestrateur")
    graphe.add_edge("agent_garantie", "orchestrateur")
    return graphe.compile()


graph = construire()


def poser(texte: str) -> dict:
    resultat = graph.invoke({"messages": [HumanMessage(texte)]})
    return {
        "categorie": resultat["categorie"],
        "reponse": resultat["reponse"],
        "trace": resultat["trace"],
    }


if __name__ == "__main__":
    print(poser("La photo img_px200_01 montre un voyant orange qui clignote."))
    print(poser("Le numéro PX200-0042 est-il encore sous garantie ?"))
