"""BERT multilingue préentraîné : il propose un mot pour le jeton masqué."""

from __future__ import annotations

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

NOM_MODELE = "bert-base-multilingual-cased"


def completer(texte: str | None = None, k: int = 5) -> list[tuple[str, float]]:
    tokenizer = AutoTokenizer.from_pretrained(NOM_MODELE)
    modele = AutoModelForMaskedLM.from_pretrained(NOM_MODELE)
    modele.eval()
    if texte is None:
        texte = f"Rabat est la {tokenizer.mask_token} du Maroc."
    entrees = tokenizer(texte, return_tensors="pt")
    position = (entrees["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0].item()
    with torch.no_grad():
        scores = modele(**entrees).logits[0, position]
    probabilites = torch.softmax(scores, dim=-1)
    valeurs, indices = torch.topk(probabilites, k)
    return [(tokenizer.decode([indice]), valeur.item()) for indice, valeur in zip(indices, valeurs)]


if __name__ == "__main__":
    for mot, proba in completer():
        print(f"{mot}\t{proba:.4f}")
