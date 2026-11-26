"""RAG agentique : l'agent décide d'appeler le retriever, puis formule la réponse."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS = Path(__file__).resolve().parent / "corpus" / "these_demo.txt"
PASSAGES = [morceau.strip() for morceau in CORPUS.read_text(encoding="utf-8").split("\n\n") if morceau.strip()]
VECTEUR = TfidfVectorizer().fit(PASSAGES)
PROMPT = (
    "Vous êtes un assistant spécialisé dans une thèse de doctorat. "
    "Répondez seulement à partir des passages fournis par l'outil."
)


def chercher(query: str) -> str:
    scores = cosine_similarity(VECTEUR.transform([query]), VECTEUR.transform(PASSAGES)).ravel()
    ordre = scores.argsort()[::-1][:2]
    return "\n".join(PASSAGES[int(indice)] for indice in ordre)


@tool
def retriever_tool(query: str) -> str:
    """Cherche le titre, l'auteur, la directrice, le jury ou le résumé de la thèse."""
    return chercher(query)


def _modele():
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)
    return None


class SimpleAgentState(TypedDict):
    messages: Annotated[Sequence, add_messages]


def agent_node(state: SimpleAgentState) -> dict:
    dernier = state["messages"][-1]
    if isinstance(dernier, ToolMessage):
        return {"messages": [AIMessage(content=dernier.content)]}
    modele = _modele()
    if modele is None:
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "retriever_tool",
                        "args": {"query": dernier.content},
                        "id": "appel-retriever",
                        "type": "tool_call",
                    }],
                )
            ]
        }
    reponse = modele.bind_tools([retriever_tool]).invoke(
        [SystemMessage(content=PROMPT), *state["messages"]]
    )
    return {"messages": [reponse]}


def should_continue(state: SimpleAgentState) -> Literal["tools", "end"]:
    dernier = state["messages"][-1]
    if getattr(dernier, "tool_calls", None):
        return "tools"
    return "end"


def construire():
    workflow = StateGraph(SimpleAgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode([retriever_tool]))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile()


graph = construire()


def poser(question: str) -> str:
    resultat = graph.invoke({"messages": [HumanMessage(question)]})
    return resultat["messages"][-1].content


if __name__ == "__main__":
    print(poser("Qui est l'auteur et qui est la directrice de la thèse ?"))
