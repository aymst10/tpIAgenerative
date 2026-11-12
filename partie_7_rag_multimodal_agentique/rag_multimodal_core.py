from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import chromadb
import requests
import torch
import open_clip
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "chroma_pdf"
COLLECTION_NAME = "pdf_clip_vit_b32"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2-vision"

_clip_model = None
_preprocess = None
_tokenizer = None


def _load_clip():
    global _clip_model, _preprocess, _tokenizer
    if _clip_model is None:
        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME,
            pretrained=PRETRAINED,
        )
        _clip_model = model.to(DEVICE).eval()
        _preprocess = preprocess
        _tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    return _clip_model, _preprocess, _tokenizer


def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )


def encoder_textes(textes: list[str]) -> list[list[float]]:
    model, _, tokenizer = _load_clip()
    tokens = tokenizer(textes).to(DEVICE)
    with torch.inference_mode():
        vecteurs = model.encode_text(tokens)
        vecteurs = vecteurs / vecteurs.norm(dim=-1, keepdim=True)
    return vecteurs.cpu().tolist()


def encoder_image(image_path: str | Path) -> list[float]:
    model, preprocess, _ = _load_clip()
    with Image.open(image_path) as image:
        tenseur = preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        vecteur = model.encode_image(tenseur)
        vecteur = vecteur / vecteur.norm(dim=-1, keepdim=True)
    return vecteur[0].cpu().tolist()


def rechercher(
    texte: str | None = None,
    image: str | Path | None = None,
    type_resultat: str | None = None,
    k: int = 5,
) -> dict[str, Any]:
    if (texte is None) == (image is None):
        raise ValueError("Fournissez soit un texte, soit un chemin d'image.")
    if type_resultat not in (None, "texte", "image"):
        raise ValueError("type_resultat doit être None, 'texte' ou 'image'.")

    collection = _collection()
    total = collection.count()
    if total == 0:
        raise ValueError(
            "La collection Chroma est vide. Exécutez d'abord l'indexation du notebook."
        )

    embedding = encoder_textes([texte])[0] if texte is not None else encoder_image(image)
    options = {"where": {"type": type_resultat}} if type_resultat else {}

    return collection.query(
        query_embeddings=[embedding],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
        **options,
    )


def recuperer_sources(
    question: str,
    k: int = 6,
    type_resultat: str | None = None,
    image_requete: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resultats = rechercher(
        texte=question if image_requete is None else None,
        image=image_requete,
        type_resultat=type_resultat,
        k=k,
    )

    sources = []
    for index, (document, metadata, distance) in enumerate(
        zip(
            resultats["documents"][0],
            resultats["metadatas"][0],
            resultats["distances"][0],
        ),
        start=1,
    ):
        sources.append(
            {
                "reference": f"S{index}",
                "type": metadata["type"],
                "pdf": metadata["pdf"],
                "page": metadata["page"],
                "source": metadata["source"],
                "contenu": document,
                "similarite": 1 - distance,
            }
        )
    return resultats, sources


def _image_base64(path: str | Path) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        tmp = BASE_DIR / ".tmp_mcp_image.jpg"
        image.save(tmp, format="JPEG", quality=85)
    try:
        return base64.b64encode(tmp.read_bytes()).decode("utf-8")
    finally:
        tmp.unlink(missing_ok=True)


def generer_reponse_ollama(
    question: str,
    sources: list[dict[str, Any]],
    model: str = OLLAMA_MODEL,
    max_images: int = 3,
) -> str:
    contexte = []
    images = []

    for source in sources:
        entree = {
            "reference": source["reference"],
            "type": source["type"],
            "pdf": source["pdf"],
            "page": source["page"],
            "contenu": source["contenu"],
        }
        contexte.append(entree)

        if source["type"] == "image" and len(images) < max_images:
            chemin = Path(source["source"])
            if chemin.is_file():
                images.append(_image_base64(chemin))

    prompt = (
        "Tu es un assistant RAG multimodal. Réponds en français uniquement "
        "à partir des sources fournies. Cite les références [S1], [S2], etc. "
        "Si l'information manque, dis-le clairement.\n\n"
        f"Question : {question}\n\n"
        "Sources :\n"
        f"{json.dumps(contexte, ensure_ascii=False, indent=2)}"
    )

    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": images,
            }
        ],
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["message"]["content"]
    except Exception as exc:
        return (
            "Génération non exécutée. Lancez Ollama avec un modèle open source "
            f"compatible, par exemple `{model}`. Détail : {exc}"
        )


def rag(
    question: str,
    k: int = 6,
    type_resultat: str | None = None,
    image_requete: str | Path | None = None,
    model: str = OLLAMA_MODEL,
) -> dict[str, Any]:
    resultats, sources = recuperer_sources(
        question=question,
        k=k,
        type_resultat=type_resultat,
        image_requete=image_requete,
    )
    reponse = generer_reponse_ollama(question, sources, model=model)
    return {
        "question": question,
        "reponse": reponse,
        "sources": sources,
        "resultats": resultats,
    }
