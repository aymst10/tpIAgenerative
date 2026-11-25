"""Partie A : agents LangChain, outils, mémoire, garde-fous et RAG."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
    PIIMiddleware,
    before_agent,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_experimental.utilities import PythonREPL
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MOTS_INTERDITS = ("mot_interdit", "hack", "exploit", "malware")

TEXTES = [
    "Je suis Mohamed Youssfi, professeur d'informatique à l'ENSET Mohammedia, Université Hassan II de Casablanca.",
    "J'ai obtenu le doctorat d'État en 2015, le doctorat de troisième cycle en 1996 et le diplôme de professeur de second cycle en 1993.",
    "Je suis originaire de Ouarzazate et j'ai fait mon lycée technique à Marrakech.",
    "Mes recherches portent sur les systèmes informatiques parallèles et distribués.",
]


def charger_env() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def modele_disponible() -> bool:
    charger_env()
    return bool(os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OLLAMA_MODEL"))


def creer_modele():
    charger_env()
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)
    if os.getenv("OLLAMA_MODEL"):
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.environ["OLLAMA_MODEL"], temperature=0)
    raise RuntimeError("Ajoutez OPENAI_API_KEY, GROQ_API_KEY ou OLLAMA_MODEL dans le fichier .env.")


@tool
def search(query: str) -> str:
    """Cherche des nouvelles locales pour une requête."""
    return f"Nouvelles pour {query} : temps glacial, conditions météo délicates."


@tool
def get_weather(location: str) -> str:
    """Donne la météo d'une ville."""
    return f"Weather in {location}: Sunny, 32°C"


@tool
def get_employee_info(name: str) -> str:
    """Donne le poste et le salaire d'un employé connu."""
    return f"{name} : salaire 12000, poste Developper"


@tool
def division(a: float, b: float) -> float:
    """Divise a par b."""
    return a / b


@tool
def web_search(query: str, num_results: int = 5) -> str:
    """Recherche le web avec DuckDuckGo."""
    from ddgs import DDGS

    resultats = DDGS().text(query=query, max_results=num_results)
    if not resultats:
        return f"Aucun résultat pour {query}"
    lignes = [f"Recherche : {query}"]
    for rang, resultat in enumerate(resultats, start=1):
        lignes.append(f"{rang}. {resultat.get('title', '')}. {resultat.get('body', '')}. {resultat.get('href', '')}")
    return "\n".join(lignes)


@tool
def kb_search(query: str) -> str:
    """Cherche dans la biographie de Mohamed Youssfi."""
    return chercher_biographie(query)


def chercher_biographie(requete: str) -> str:
    vecteur = TfidfVectorizer().fit(TEXTES)
    scores = cosine_similarity(vecteur.transform([requete]), vecteur.transform(TEXTES)).ravel()
    ordre = scores.argsort()[::-1][:2]
    return "\n".join(TEXTES[i] for i in ordre if scores[i] > 0) or TEXTES[0]


def demo_repl() -> str:
    return PythonREPL().run('print(f"la somme de 5 et 9 est {5+9}")')


def message_erreur_outil(erreur: Exception) -> str:
    return f"Tool error: Please check your input and try again. ({erreur})"


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Renvoie l'erreur de l'outil au modèle au lieu d'arrêter l'agent."""
    try:
        return handler(request)
    except Exception as erreur:
        return ToolMessage(content=message_erreur_outil(erreur), tool_call_id=request.tool_call["id"])


@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    """Choisit le petit modèle en test et le grand modèle en production."""
    from langchain_openai import ChatOpenAI

    env = request.runtime.context.get("env", "test")
    nom = "gpt-4o" if env == "prod" else "gpt-4o-mini"
    return handler(request.override(model=ChatOpenAI(model=nom, temperature=0)))


@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    """Adapte le prompt au rôle expert ou débutant."""
    role = request.runtime.context.get("user_role", "user")
    base = "You are a helpful assistant."
    if role == "expert":
        return f"{base} Provide detailed technical responses."
    if role == "beginner":
        return f"{base} Explain concepts simply and avoid jargon."
    return base


def contenu_bloque(texte: str) -> bool:
    minuscules = texte.lower()
    return any(mot in minuscules for mot in MOTS_INTERDITS)


@before_agent(can_jump_to=["end"])
def content_filter(state: AgentState, runtime: Runtime):
    """Arrête la demande avant le modèle si elle contient un mot interdit."""
    if not state["messages"] or state["messages"][0].type != "human":
        return None
    if not contenu_bloque(state["messages"][0].content):
        return None
    return {
        "messages": [{"role": "assistant", "content": "Je ne peux pas traiter cette demande. Reformulez-la."}],
        "jump_to": "end",
    }


def agent_simple():
    return create_agent(creer_modele(), tools=[], system_prompt="You are a helpful assistant")


def agent_memoire():
    return create_agent(
        creer_modele(),
        tools=[],
        system_prompt="You are a helpful assistant",
        checkpointer=InMemorySaver(),
    )


def agent_outils():
    return create_agent(
        creer_modele(),
        tools=[search, get_weather, get_employee_info, web_search],
        system_prompt="Utilise un outil dès que la question porte sur la météo, un employé ou une recherche.",
        middleware=[handle_tool_errors],
    )


def agent_garde_fou():
    return create_agent(
        creer_modele(),
        tools=[search],
        middleware=[
            content_filter,
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
        ],
    )


def agent_validation_humaine():
    return create_agent(
        creer_modele(),
        tools=[get_employee_info],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"get_employee_info": True})],
        checkpointer=InMemorySaver(),
    )


def agent_rag():
    return create_agent(
        creer_modele(),
        tools=[kb_search],
        system_prompt="Réponds uniquement à partir de l'outil kb_search. Cite l'ENSET si elle apparaît.",
    )


def executer() -> dict:
    try:
        division.invoke({"a": 5, "b": 0})
        erreur = ""
    except Exception as probleme:
        erreur = message_erreur_outil(probleme)
    return {
        "meteo": get_weather.invoke({"location": "Marrakech"}),
        "employe": get_employee_info.invoke({"name": "Mohamed"}),
        "erreur_division": erreur,
        "biographie_enset": "ENSET" in chercher_biographie("professeur ENSET"),
        "garde_fou": contenu_bloque("cette phrase contient mot_interdit"),
        "garde_fou_ok": not contenu_bloque("Quelle est la météo à Casablanca ?"),
        "repl": demo_repl().strip(),
    }


if __name__ == "__main__":
    print(executer())
