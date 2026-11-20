"""Mini GPT : deux blocs causaux, quatre têtes, génération par température."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class BlocGPT(nn.Module):
    def __init__(self, dimension: int = 64, tetes: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, tetes, batch_first=True)
        self.norm2 = nn.LayerNorm(dimension)
        self.mlp = nn.Sequential(
            nn.Linear(dimension, 256),
            nn.GELU(),
            nn.Linear(256, dimension),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        longueur = x.size(1)
        masque = torch.triu(torch.ones(longueur, longueur, dtype=torch.bool, device=x.device), diagonal=1)
        normalise = self.norm1(x)
        attention, _ = self.attention(normalise, normalise, normalise, attn_mask=masque, need_weights=False)
        x = x + attention
        x = x + self.mlp(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, taille_vocab: int, longueur: int = 64, dimension: int = 64, tetes: int = 4) -> None:
        super().__init__()
        self.longueur = longueur
        self.tokens = nn.Embedding(taille_vocab, dimension)
        self.positions = nn.Embedding(longueur, dimension)
        self.blocs = nn.ModuleList([BlocGPT(dimension, tetes) for _ in range(2)])
        self.norme = nn.LayerNorm(dimension)
        self.tete = nn.Linear(dimension, taille_vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        index = torch.arange(x.size(1), device=x.device)
        h = self.tokens(x) + self.positions(index)
        for bloc in self.blocs:
            h = bloc(h)
        return self.tete(self.norme(h))


def charger_corpus(chemin: Path | None = None):
    chemin = chemin or Path(__file__).resolve().parent / "corpus.txt"
    texte = chemin.read_text(encoding="utf-8")
    caracteres = sorted(set(texte))
    stoi = {caractere: i for i, caractere in enumerate(caracteres)}
    itos = {i: caractere for caractere, i in stoi.items()}
    tokens = torch.tensor([stoi[caractere] for caractere in texte], dtype=torch.long)
    return texte, stoi, itos, tokens


def fenetres(tokens: torch.Tensor, longueur: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    entrees, cibles = [], []
    for debut in range(0, len(tokens) - longueur - 1, longueur):
        entrees.append(tokens[debut : debut + longueur])
        cibles.append(tokens[debut + 1 : debut + 1 + longueur])
    return torch.stack(entrees), torch.stack(cibles)


def entrainer(modele: MiniGPT, x: torch.Tensor, y: torch.Tensor, epochs: int = 40) -> list[float]:
    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=3e-3)
    historique = []
    modele.train()
    for _ in range(epochs):
        optimiseur.zero_grad()
        logits = modele(x)
        perte = critere(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        perte.backward()
        optimiseur.step()
        historique.append(perte.item())
    return historique


@torch.no_grad()
def generer(modele: MiniGPT, stoi: dict, itos: dict, amorce: str, n: int = 200, temperature: float = 1.0) -> str:
    modele.eval()
    ids = [stoi.get(caractere, 0) for caractere in amorce]
    for _ in range(n):
        contexte = torch.tensor(ids[-modele.longueur :], dtype=torch.long).unsqueeze(0)
        logits = modele(contexte)[0, -1] / temperature
        probs = torch.softmax(logits, dim=-1)
        suivant = torch.multinomial(probs, 1).item()
        ids.append(suivant)
    return "".join(itos[i] for i in ids)


@torch.no_grad()
def causalite_respectee(modele: MiniGPT, stoi: dict) -> bool:
    """Changer un caractère futur ne doit pas changer les logits précédents."""
    modele.eval()
    ids = torch.tensor([[stoi.get(c, 0) for c in "bonjour le modele"]], dtype=torch.long)
    if ids.size(1) < 8:
        return False
    avant = modele(ids).clone()
    modifie = ids.clone()
    modifie[0, -1] = (modifie[0, -1] + 1) % modele.tete.out_features
    apres = modele(modifie)
    return torch.allclose(avant[0, :-1], apres[0, :-1], atol=1e-5)


def executer() -> dict:
    torch.manual_seed(42)
    _, stoi, itos, tokens = charger_corpus()
    x, y = fenetres(tokens)
    modele = MiniGPT(len(stoi))
    historique = entrainer(modele, x, y)
    return {
        "perte_finale": historique[-1],
        "causal": causalite_respectee(modele, stoi),
        "generations": {
            temperature: generer(modele, stoi, itos, "Bonjour", temperature=temperature)
            for temperature in (0.5, 1.0, 1.5)
        },
    }


if __name__ == "__main__":
    print(executer()["perte_finale"])
