"""Exercice 1 : salaire selon l'ancienneté et le niveau d'expertise."""

from __future__ import annotations

import torch
from torch import nn


def generer_donnees(n: int = 300, graine: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    generateur = torch.Generator().manual_seed(graine)
    anciennete = torch.randint(0, 21, (n, 1), generator=generateur).float()
    expertise = torch.randint(1, 6, (n, 1), generator=generateur).float()
    bruit = torch.randn(n, 1, generator=generateur) * 500
    salaires = 4000 + 600 * anciennete + 1500 * expertise + bruit
    entrees = torch.cat([anciennete, expertise], dim=1)
    return entrees, salaires


def preparer(entrees: torch.Tensor, salaires: torch.Tensor, part_train: float = 0.8):
    n = entrees.shape[0]
    indices = torch.randperm(n)
    limite = int(part_train * n)
    train, test = indices[:limite], indices[limite:]

    x_train, x_test = entrees[train], entrees[test]
    y_train, y_test = salaires[train] / 1000, salaires[test] / 1000

    moyenne = x_train.mean(dim=0, keepdim=True)
    ecart = x_train.std(dim=0, keepdim=True)
    return {
        "x_train": (x_train - moyenne) / ecart,
        "x_test": (x_test - moyenne) / ecart,
        "y_train": y_train,
        "y_test": y_test,
        "moyenne": moyenne,
        "ecart": ecart,
    }


def entrainer(x_train: torch.Tensor, y_train: torch.Tensor, epochs: int = 500):
    modele = nn.Linear(2, 1)
    critere = nn.MSELoss()
    optimiseur = torch.optim.SGD(modele.parameters(), lr=0.05)
    historique = []

    modele.train()
    for epoch in range(epochs):
        optimiseur.zero_grad()
        predictions = modele(x_train)
        perte = critere(predictions, y_train)
        perte.backward()
        optimiseur.step()
        historique.append(perte.item())
    return modele, historique


def evaluer(modele: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor) -> float:
    modele.eval()
    with torch.no_grad():
        ecart = (modele(x_test) * 1000 - y_test * 1000).abs().mean()
    return ecart.item()


def predire(
    modele: nn.Module,
    anciennete: float,
    expertise: float,
    moyenne: torch.Tensor,
    ecart: torch.Tensor,
) -> float:
    salarie = torch.tensor([[anciennete, expertise]])
    salarie = (salarie - moyenne) / ecart
    modele.eval()
    with torch.no_grad():
        return (modele(salarie) * 1000).item()


def coefficients_origine(modele: nn.Linear, moyenne: torch.Tensor, ecart: torch.Tensor) -> dict:
    """Repasse les poids appris sur données normalisées vers les dirhams."""
    poids = modele.weight.detach().view(-1)
    biais = modele.bias.detach()
    poids_dh = poids / ecart.view(-1) * 1000
    biais_dh = (biais - (poids * moyenne.view(-1) / ecart.view(-1)).sum()) * 1000
    return {
        "anciennete_dh": poids_dh[0].item(),
        "expertise_dh": poids_dh[1].item(),
        "biais_dh": biais_dh.item(),
    }


def executer() -> dict:
    entrees, salaires = generer_donnees()
    jeux = preparer(entrees, salaires)
    modele, historique = entrainer(jeux["x_train"], jeux["y_train"])
    return {
        "forme_x": tuple(entrees.shape),
        "forme_y": tuple(salaires.shape),
        "salaire_moyen": salaires.mean().item(),
        "entrees": entrees,
        "salaires": salaires,
        "historique": historique,
        "mae": evaluer(modele, jeux["x_test"], jeux["y_test"]),
        "prediction_7_ans_expertise_4": predire(modele, 7, 4, jeux["moyenne"], jeux["ecart"]),
        "coefficients": coefficients_origine(modele, jeux["moyenne"], jeux["ecart"]),
    }


if __name__ == "__main__":
    resultat = executer()
    print("formes", resultat["forme_x"], resultat["forme_y"])
    print("salaire moyen", round(resultat["salaire_moyen"], 2))
    print("MAE", round(resultat["mae"], 2))
    print("prédiction", round(resultat["prediction_7_ans_expertise_4"], 2))
    print(resultat["coefficients"])
