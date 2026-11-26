"""Recherche documentaire locale : manuel et description de la photo."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOSSIER = Path(__file__).resolve().parent
MANUEL = DOSSIER / "manuels" / "px200.md"
FIGURE = DOSSIER / "figures" / "img_px200_01.json"
IMAGE = DOSSIER / "figures" / "img_px200_01.png"


def assurer_figure() -> Path:
    if IMAGE.exists():
        return IMAGE
    image = Image.new("RGB", (240, 180), "white")
    ImageDraw.Draw(image).polygon([(120, 30), (40, 150), (200, 150)], fill=(255, 140, 0))
    image.save(IMAGE)
    return IMAGE


def _passages() -> list[str]:
    textes = [MANUEL.read_text(encoding="utf-8")]
    if FIGURE.exists():
        textes.append(FIGURE.read_text(encoding="utf-8"))
    return textes


def chercher(requete: str) -> str:
    passages = _passages()
    bas = requete.lower()
    if any(mot in bas for mot in ("voyant", "orange", "photo", "img_")):
        return "\n".join(passages)
    vecteur = TfidfVectorizer().fit(passages)
    scores = cosine_similarity(vecteur.transform([requete]), vecteur.transform(passages)).ravel()
    return passages[int(scores.argmax())]


def rag_multimodal(requete: str) -> str:
    """Même recherche, avec le préfixe attendu quand l'appel vient du serveur MCP."""
    return "[outil MCP rag_multimodal]\n" + chercher(requete)
