"""Étape 4 : recherche par similarité cosinus, requête texte ou image."""

from __future__ import annotations

from pathlib import Path

from embeddings import encoder_image, encoder_textes
from indexation import collection


def rechercher(
    texte: str | None = None,
    image: str | Path | None = None,
    k: int = 5,
    type_resultat: str | None = None,
) -> list[dict]:
    if (texte is None) == (image is None):
        raise ValueError("Fournissez soit un texte, soit un chemin d'image.")
    if type_resultat not in (None, "texte", "image"):
        raise ValueError("type_resultat vaut 'texte', 'image' ou None.")

    base = collection()
    total = base.count()
    if total == 0:
        raise ValueError("La collection est vide. Exécutez d'abord l'indexation.")

    vecteur = encoder_textes([texte])[0] if texte is not None else encoder_image(image)
    parametres = {"where": {"type": type_resultat}} if type_resultat else {}
    resultat = base.query(
        query_embeddings=[vecteur],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
        **parametres,
    )

    trouvailles = []
    for index, (document, meta, distance) in enumerate(
        zip(resultat["documents"][0], resultat["metadatas"][0], resultat["distances"][0]),
        start=1,
    ):
        trouvailles.append(
            {
                "rang": index,
                "type": meta["type"],
                "page": meta["page"],
                "source": meta.get("source") or "",
                "contenu": document,
                "similarite": 1 - distance,
            }
        )
    return trouvailles


def formater(trouvailles: list[dict]) -> str:
    lignes = []
    for element in trouvailles:
        lignes.append(
            f"[S{element['rang']}] page {element['page']} ({element['type']}, "
            f"similarité {element['similarite']:.3f})\n{element['contenu']}"
        )
    return "\n\n".join(lignes)
