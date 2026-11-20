"""GPT-2 préentraîné : il poursuit un texte, un token après l'autre."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NOM_MODELE = "gpt2"


def charger():
    tokenizer = AutoTokenizer.from_pretrained(NOM_MODELE)
    modele = AutoModelForCausalLM.from_pretrained(NOM_MODELE)
    tokenizer.pad_token = tokenizer.eos_token
    modele.config.pad_token_id = tokenizer.pad_token_id
    modele.eval()
    return tokenizer, modele


def poursuivre(texte: str = "Artificial intelligence can help people", max_new_tokens: int = 50) -> str:
    tokenizer, modele = charger()
    entrees = tokenizer(texte, return_tensors="pt")
    with torch.no_grad():
        sortie = modele.generate(
            **entrees,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
        )
    return tokenizer.decode(sortie[0], skip_special_tokens=True)


if __name__ == "__main__":
    print(poursuivre())
