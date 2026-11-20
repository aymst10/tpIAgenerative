"""Étape 2 : CLIP ViT-B-32, texte et image dans le même espace, vecteurs normalisés."""

from __future__ import annotations

from pathlib import Path

import open_clip
import torch
from PIL import Image

MODELE = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"

_modele = None
_preprocess = None
_tokenizer = None


def charger_clip():
    global _modele, _preprocess, _tokenizer
    if _modele is None:
        modele, _, preprocess = open_clip.create_model_and_transforms(MODELE, pretrained=PRETRAINED)
        _modele = modele.to(APPAREIL).eval()
        _preprocess = preprocess
        _tokenizer = open_clip.get_tokenizer(MODELE)
    return _modele, _preprocess, _tokenizer


def _normaliser(vecteur: torch.Tensor) -> torch.Tensor:
    return vecteur / vecteur.norm(dim=-1, keepdim=True)


def encoder_textes(textes: list[str]) -> list[list[float]]:
    modele, _, tokenizer = charger_clip()
    jetons = tokenizer(textes).to(APPAREIL)
    with torch.inference_mode():
        vecteurs = _normaliser(modele.encode_text(jetons))
    return vecteurs.cpu().tolist()


def encoder_image(chemin: str | Path) -> list[float]:
    modele, preprocess, _ = charger_clip()
    with Image.open(chemin) as image:
        tenseur = preprocess(image.convert("RGB")).unsqueeze(0).to(APPAREIL)
    with torch.inference_mode():
        vecteur = _normaliser(modele.encode_image(tenseur))
    return vecteur[0].cpu().tolist()
