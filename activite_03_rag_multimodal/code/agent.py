"""Étape 6 : agent ReAct. Le LLM décide, l'outil de recherche observe, puis il répond."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from outil import retriever_tool

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

SYSTEME = """Tu es un agent RAG multimodal. Tu réponds en français.
Pour toute question sur l'article Attention Is All You Need, appelle retriever_tool.
Appuie ta réponse seulement sur les passages retrouvés et cite [S1], [S2].
Si l'information n'est pas dans les passages, dis-le."""


class EtatAgent(TypedDict):
    messages: Annotated[list, add_messages]


def _modele():
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)
    return None


def _question(messages: list) -> str:
    for message in messages:
        if getattr(message, "type", "") == "human":
            contenu = message.content
            return contenu if isinstance(contenu, str) else str(contenu)
    return ""


def noeud_agent(etat: EtatAgent) -> dict:
    messages = list(etat["messages"])
    dernier = messages[-1]
    modele = _modele()

    if getattr(dernier, "type", "") == "tool":
        if modele is None:
            return {"messages": [AIMessage(content="D'après les passages retrouvés :\n\n" + dernier.content)]}
        reponse = modele.invoke(
            [
                SystemMessage(content=SYSTEME),
                HumanMessage(content=f"Question : {_question(messages)}\n\nPassages :\n{dernier.content}"),
            ]
        )
        return {"messages": [reponse]}

    if modele is not None:
        return {"messages": [modele.bind_tools([retriever_tool]).invoke([SystemMessage(content=SYSTEME), *messages])]}

    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retriever_tool",
                        "args": {"requete": _question(messages), "k": 4},
                        "id": "recherche-1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }


def continuer(etat: EtatAgent) -> Literal["tools", "end"]:
    if getattr(etat["messages"][-1], "tool_calls", None):
        return "tools"
    return "end"


def construire_graphe():
    workflow = StateGraph(EtatAgent)
    workflow.add_node("agent", noeud_agent)
    workflow.add_node("tools", ToolNode([retriever_tool]))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", continuer, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    return workflow.compile()


graph = construire_graphe()


def poser(question: str) -> str:
    resultat = graph.invoke({"messages": [HumanMessage(question)]})
    return resultat["messages"][-1].content
