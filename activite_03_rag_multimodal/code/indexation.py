"""Étape 3 : ChromaDB, identifiant SHA-256, textes et images avec métadonnées."""

from __future__ import annotations

import hashlib

import chromadb

from chemins import CHROMA, COLLECTION
from embeddings import encoder_image, encoder_textes
from extraction import extraire


def collection():
    client = chromadb.PersistentClient(path=str(CHROMA))
    return client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def _identifiant(doc_id: str, element: dict) -> str:
    brut = f"{doc_id}|{element['type']}|{element['page']}|{element['fragment']}"
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()


def indexer(reindexer: bool = False) -> dict:
    contenu = extraire()
    base = collection()
    if reindexer:
        existants = base.get(where={"doc_id": contenu["doc_id"]}, include=[])
        if existants["ids"]:
            base.delete(ids=existants["ids"])

    deja = base.get(where={"doc_id": contenu["doc_id"]}, include=[])
    if deja["ids"] and not reindexer:
        return {
            "doc_id": contenu["doc_id"],
            "ajoutes": 0,
            "total": base.count(),
            "message": "Document déjà indexé. Relancez avec reindexer=True pour recommencer.",
        }

    elements = contenu["fragments"] + contenu["images"]
    identifiants = []
    documents = []
    metadonnees = []
    vecteurs = []

    textes = [element for element in elements if element["type"] == "texte"]
    if textes:
        vecteurs_texte = encoder_textes([element["contenu"] for element in textes])
        for element, vecteur in zip(textes, vecteurs_texte):
            identifiants.append(_identifiant(contenu["doc_id"], element))
            documents.append(element["contenu"])
            metadonnees.append(
                {
                    "type": "texte",
                    "page": element["page"],
                    "doc_id": contenu["doc_id"],
                    "source": "",
                }
            )
            vecteurs.append(vecteur)

    for element in contenu["images"]:
        identifiants.append(_identifiant(contenu["doc_id"], element))
        documents.append(element["contenu"])
        metadonnees.append(
            {
                "type": "image",
                "page": element["page"],
                "doc_id": contenu["doc_id"],
                "source": element["chemin"],
            }
        )
        vecteurs.append(encoder_image(element["chemin"]))

    if identifiants:
        base.upsert(
            ids=identifiants,
            documents=documents,
            metadatas=metadonnees,
            embeddings=vecteurs,
        )
    return {
        "doc_id": contenu["doc_id"],
        "ajoutes": len(identifiants),
        "textes": len(textes),
        "images": len(contenu["images"]),
        "total": base.count(),
    }


if __name__ == "__main__":
    print(indexer())
