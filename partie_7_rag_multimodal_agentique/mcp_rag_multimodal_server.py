from mcp.server.fastmcp import FastMCP

from rag_multimodal_core import OLLAMA_MODEL, rag


mcp = FastMCP("rag-multimodal-agentique")


@mcp.tool()
def question_pdf(
    question: str,
    type_resultat: str = "tous",
    k: int = 6,
    model: str = OLLAMA_MODEL,
) -> str:
    """
    Interroger les PDF indexés par le RAG multimodal.

    type_resultat doit valoir "tous", "texte" ou "image".
    """
    if type_resultat not in ("tous", "texte", "image"):
        raise ValueError("type_resultat doit valoir 'tous', 'texte' ou 'image'.")

    filtre = None if type_resultat == "tous" else type_resultat
    sortie = rag(
        question=question,
        type_resultat=filtre,
        k=max(1, min(int(k), 12)),
        model=model,
    )

    lignes = [sortie["reponse"], "", "Sources:"]
    for source in sortie["sources"]:
        lignes.append(
            f"[{source['reference']}] {source['pdf']} "
            f"p.{source['page']} ({source['type']}, "
            f"similarité {source['similarite']:.3f})"
        )
    return "\n".join(lignes)


if __name__ == "__main__":
    mcp.run()
