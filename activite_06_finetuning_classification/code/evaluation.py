"""Prédiction gloutonne et scores de classification JSON."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chemins import BASE, CLES, VALIDATION, device, dtype


def lire_jsonl(chemin=VALIDATION) -> list[dict]:
    lignes = Path(chemin).read_text(encoding="utf-8").splitlines()
    return [json.loads(ligne) for ligne in lignes if ligne.strip()]


def charger_base(source: str = BASE):
    """Charge le tokenizer et le modèle de base, ou un modèle déjà fusionné."""
    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    modele = AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(device)
    modele.eval()
    return tokenizer, modele


def predire(modele, tokenizer, messages_prompt, max_new_tokens: int = 64) -> str:
    """Décode seulement les nouveaux tokens, en glouton, pour rester reproductible."""
    texte = tokenizer.apply_chat_template(
        messages_prompt, tokenize=False, add_generation_prompt=True
    )
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        sortie = modele.generate(
            **entree,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    nouveaux = sortie[0][entree["input_ids"].shape[1] :]
    return tokenizer.decode(nouveaux, skip_special_tokens=True).strip()


def parser_json(brut: str) -> dict | None:
    try:
        pred = json.loads(brut)
    except json.JSONDecodeError:
        return None
    if not isinstance(pred, dict):
        return None
    return pred


def evaluer(modele, tokenizer, exemples: list[dict], nom: str = "", afficher_erreurs: int = 3) -> dict:
    """JSON strict, puis exactitude de categorie, priorite, bloquant et des trois ensemble."""
    n = len(exemples)
    ok = {cle: 0 for cle in ["json_valide", *CLES, "exact"]}
    erreurs = []

    for exemple in exemples:
        messages = exemple["messages"]
        attendu = json.loads(messages[-1]["content"])
        brut = predire(modele, tokenizer, messages[:-1])
        pred = parser_json(brut)
        if pred is None:
            erreurs.append((messages[1]["content"], brut, attendu))
            continue
        ok["json_valide"] += 1
        bons = {cle: pred.get(cle) == attendu[cle] for cle in CLES}
        for cle in CLES:
            ok[cle] += int(bons[cle])
        ok["exact"] += int(all(bons.values()))
        if not all(bons.values()):
            erreurs.append((messages[1]["content"], brut, attendu))

    resultat = {cle: valeur / n for cle, valeur in ok.items()}
    print(f"\n=== {nom} ({n} exemples) ===")
    print(f"  JSON valide           : {resultat['json_valide']:.0%}")
    print(f"  catégorie correcte    : {resultat['categorie']:.0%}")
    print(f"  priorité correcte     : {resultat['priorite']:.0%}")
    print(f"  bloquant correct      : {resultat['bloquant']:.0%}")
    print(f"  correspondance exacte : {resultat['exact']:.0%}")
    for tache, brut, attendu in erreurs[:afficher_erreurs]:
        print(f"  x {tache}\n      obtenu  : {brut}\n      attendu : {json.dumps(attendu, ensure_ascii=False)}")
    return resultat


def comparer(reference: dict, candidat: dict, titre_candidat: str = "fine-tuné") -> None:
    print(f"\n{'métrique':<24}{'base':>8}{titre_candidat:>12}")
    for cle in ["json_valide", *CLES, "exact"]:
        print(f"{cle:<24}{reference[cle]:>8.0%}{candidat[cle]:>12.0%}")
