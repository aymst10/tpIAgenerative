"""Chemins partagés de l'activité 3."""

from pathlib import Path

ACTIVITE = Path(__file__).resolve().parents[1]
DOCUMENTS = ACTIVITE / "documents"
IMAGES = ACTIVITE / "images"
CHROMA = ACTIVITE / "chroma"
COLLECTION = "attention_clip"


def pdf_source() -> Path:
    candidats = sorted(DOCUMENTS.glob("*.pdf"))
    if not candidats:
        raise FileNotFoundError(
            "Placez le PDF Attention is all you need dans activite_03_rag_multimodal/documents."
        )
    return candidats[0]
