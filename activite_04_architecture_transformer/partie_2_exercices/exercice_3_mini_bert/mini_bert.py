"""Mini BERT : attention bidirectionnelle et reconstruction de mots masqués."""

from __future__ import annotations

import random

import torch
from torch import nn

PAD, UNK, CLS, SEP, MASK = 0, 1, 2, 3, 4
LONGUEUR = 32
SPECIAUX = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}

PHRASES_TRAIN = [
    "le chat dort sur le canape",
    "le transformer lit toute la sequence",
    "l attention relie les mots entre eux",
    "bert regarde le contexte a gauche et a droite",
    "gpt ne voit pas les mots futurs",
    "rabat est la capitale du maroc",
    "le modele masque quinze pour cent des mots",
    "une couche encode les tokens et les positions",
]
PHRASES_VAL = [
    "le chien dort sur le tapis",
    "le transformer calcule l attention",
    "bert retrouve le mot masque",
]


def construire_vocabulaire(phrases: list[str]) -> dict[str, int]:
    mots = sorted({mot for phrase in phrases for mot in phrase.split()})
    vocabulaire = {nom: indice for indice, nom in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])}
    for mot in mots:
        vocabulaire[mot] = len(vocabulaire)
    return vocabulaire


def encoder(phrase: str, vocabulaire: dict[str, int]) -> torch.Tensor:
    ids = [CLS] + [vocabulaire.get(mot, UNK) for mot in phrase.split()] + [SEP]
    ids = ids[:LONGUEUR]
    ids += [PAD] * (LONGUEUR - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def corrompre(ids: torch.Tensor, vocabulaire: dict[str, int]):
    origine = ids.clone()
    selection = torch.zeros_like(ids, dtype=torch.bool)
    ordinaires = [i for i, jeton in enumerate(ids.tolist()) if jeton > MASK]
    nombre = max(1, int(round(0.15 * len(ordinaires)))) if ordinaires else 0
    choisis = random.sample(ordinaires, min(nombre, len(ordinaires)))
    mots_ordinaires = [indice for nom, indice in vocabulaire.items() if nom not in SPECIAUX]
    for position in choisis:
        selection[position] = True
        tirage = random.random()
        if tirage < 0.8:
            ids[position] = MASK
        elif tirage < 0.9:
            ids[position] = random.choice(mots_ordinaires)
    return ids, origine, selection


class MiniBERT(nn.Module):
    def __init__(self, taille_vocab: int) -> None:
        super().__init__()
        self.tokens = nn.Embedding(taille_vocab, 64, padding_idx=PAD)
        self.positions = nn.Embedding(LONGUEUR, 64)
        couche = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(couche, num_layers=2, enable_nested_tensor=False)
        self.sortie = nn.Linear(64, taille_vocab)

    def forward(self, ids: torch.Tensor, masque_padding: torch.Tensor | None = None) -> torch.Tensor:
        index = torch.arange(ids.size(1), device=ids.device)
        if masque_padding is None:
            masque_padding = ids == PAD
        h = self.tokens(ids) + self.positions(index)
        h = self.encoder(h, src_key_padding_mask=masque_padding)
        return self.sortie(h)


def lot(phrases: list[str], vocabulaire: dict[str, int]):
    origines, entrees, selections = [], [], []
    for phrase in phrases:
        entree, origine, selection = corrompre(encoder(phrase, vocabulaire), vocabulaire)
        origines.append(origine)
        entrees.append(entree)
        selections.append(selection)
    return torch.stack(origines), torch.stack(entrees), torch.stack(selections)


def perte_positions(logits: torch.Tensor, origines: torch.Tensor, selections: torch.Tensor) -> torch.Tensor:
    labels = origines.clone()
    labels[~selections] = -100
    return nn.CrossEntropyLoss(ignore_index=-100)(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
    )


def entrainer(modele: MiniBERT, vocabulaire: dict[str, int], epochs: int = 40) -> list[float]:
    optimiseur = torch.optim.Adam(modele.parameters(), lr=3e-3)
    historique = []
    modele.train()
    for _ in range(epochs):
        origines, entrees, selections = lot(PHRASES_TRAIN, vocabulaire)
        optimiseur.zero_grad()
        perte = perte_positions(modele(entrees), origines, selections)
        perte.backward()
        optimiseur.step()
        historique.append(perte.item())
    return historique


@torch.no_grad()
def evaluer(modele: MiniBERT, vocabulaire: dict[str, int]) -> float:
    modele.eval()
    origines, entrees, selections = lot(PHRASES_VAL, vocabulaire)
    predits = modele(entrees).argmax(dim=-1)
    utiles = selections
    if utiles.sum() == 0:
        return 0.0
    return (predits[utiles] == origines[utiles]).float().mean().item()


@torch.no_grad()
def propositions(modele: MiniBERT, vocabulaire: dict[str, int], phrase: str, mot: str) -> list[str]:
    modele.eval()
    ids = encoder(phrase, vocabulaire)
    position = phrase.split().index(mot) + 1
    ids[position] = MASK
    scores = modele(ids.unsqueeze(0))[0, position]
    itos = {indice: nom for nom, indice in vocabulaire.items()}
    return [itos[indice] for indice in torch.topk(scores, 3).indices.tolist()]


@torch.no_grad()
def padding_ignore(modele: MiniBERT, vocabulaire: dict[str, int]) -> bool:
    modele.eval()
    ids = encoder(PHRASES_VAL[0], vocabulaire).unsqueeze(0)
    masque = ids == PAD
    avant = modele(ids, masque)
    modifie = ids.clone()
    modifie[masque] = CLS
    apres = modele(modifie, masque)
    utiles = ~masque[0]
    return torch.allclose(avant[0, utiles], apres[0, utiles], atol=1e-4)


def executer() -> dict:
    random.seed(42)
    torch.manual_seed(42)
    vocabulaire = construire_vocabulaire(PHRASES_TRAIN)
    modele = MiniBERT(len(vocabulaire))
    historique = entrainer(modele, vocabulaire)
    return {
        "perte_finale": historique[-1],
        "accuracy_validation": evaluer(modele, vocabulaire),
        "propositions": propositions(modele, vocabulaire, "le chat dort sur le canape", "chat"),
        "padding_ignore": padding_ignore(modele, vocabulaire),
    }


if __name__ == "__main__":
    print(executer())
