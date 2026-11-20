"""Série y = sin(x) et boucle commune : 10 valeurs pour prédire la suivante."""

from __future__ import annotations

import torch
from torch import nn


def jeu_sinus(longueur: int = 10):
    torch.manual_seed(42)
    periode = torch.linspace(0, 20, 200)
    serie = torch.sin(periode)
    x = torch.stack([serie[i : i + longueur] for i in range(len(serie) - longueur)])
    y = torch.stack([serie[i + longueur] for i in range(len(serie) - longueur)])
    x = x.unsqueeze(-1)
    y = y.unsqueeze(-1)
    return {
        "periode": periode,
        "serie": serie,
        "x_train": x[:150],
        "y_train": y[:150],
        "x_test": x[150:],
        "y_test": y[150:],
    }


def entrainer(modele: nn.Module, x_train, y_train, epochs: int = 300, lr: float = 0.01) -> list[float]:
    critere = nn.MSELoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    historique = []
    modele.train()
    for epoch in range(epochs):
        optimiseur.zero_grad()
        perte = critere(modele(x_train), y_train)
        perte.backward()
        optimiseur.step()
        historique.append(perte.item())
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1:3d} | Erreur : {perte.item():.6f}")
    return historique


def tester(modele: nn.Module, x_test, y_test) -> dict:
    critere = nn.MSELoss()
    modele.eval()
    with torch.no_grad():
        predictions = modele(x_test)
        erreur = critere(predictions, y_test).item()
    return {
        "predictions": predictions,
        "erreur": erreur,
        "reelle": y_test[0].item(),
        "predite": predictions[0].item(),
    }
