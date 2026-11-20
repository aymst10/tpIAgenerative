"""Étape 1 : extraire le texte par fragments et les images du PDF."""

from __future__ import annotations

import hashlib
from pathlib import Path

import fitz

from chemins import IMAGES, pdf_source


def identifiant_document(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def decouper(texte: str, taille: int = 700, chevauchement: int = 120) -> list[str]:
    morceaux = []
    debut = 0
    while debut < len(texte):
        fin = min(debut + taille, len(texte))
        morceau = texte[debut:fin].strip()
        if morceau:
            morceaux.append(morceau)
        if fin == len(texte):
            break
        debut = max(fin - chevauchement, debut + 1)
    return morceaux


def extraire(chemin: Path | None = None) -> dict:
    chemin = chemin or pdf_source()
    IMAGES.mkdir(parents=True, exist_ok=True)
    document = fitz.open(chemin)
    fragments = []
    images = []

    for numero, page in enumerate(document, start=1):
        texte = page.get_text("text").strip()
        for index, morceau in enumerate(decouper(texte), start=1):
            fragments.append(
                {
                    "type": "texte",
                    "page": numero,
                    "fragment": index,
                    "contenu": morceau,
                }
            )
        for index, image in enumerate(page.get_images(full=True), start=1):
            try:
                pixmap = fitz.Pixmap(document, image[0])
                if pixmap.n - pixmap.alpha > 3:
                    pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
                if pixmap.alpha:
                    pixmap = fitz.Pixmap(pixmap, 0)
                destination = IMAGES / f"page_{numero:02d}_image_{index:02d}.png"
                pixmap.save(destination)
            except Exception:
                continue
            images.append(
                {
                    "type": "image",
                    "page": numero,
                    "fragment": index,
                    "chemin": str(destination),
                    "contenu": f"Figure de la page {numero}, image {index}",
                }
            )

    document.close()
    return {
        "pdf": str(chemin),
        "doc_id": identifiant_document(chemin),
        "fragments": fragments,
        "images": images,
    }


if __name__ == "__main__":
    sortie = extraire()
    print(sortie["doc_id"][:12], "fragments", len(sortie["fragments"]), "images", len(sortie["images"]))
