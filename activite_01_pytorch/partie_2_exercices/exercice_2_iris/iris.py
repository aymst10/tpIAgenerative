"""Exercice 2 : classification du jeu Iris."""

from __future__ import annotations

import torch
from torch import nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


NOMS_COLONNES = (
    "longueur des sépales",
    "largeur des sépales",
    "longueur des pétales",
    "largeur des pétales",
)
ESPECES = ("setosa", "versicolor", "virginica")


def charger():
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )
    scaler = StandardScaler()
    x_train = torch.tensor(scaler.fit_transform(x_train), dtype=torch.float32)
    x_test = torch.tensor(scaler.transform(x_test), dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)
    return x_train, x_test, y_train, y_test, scaler


def construire(couche_cachee: bool = True) -> nn.Module:
    if couche_cachee:
        return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    return nn.Linear(4, 3)


def entrainer(modele: nn.Module, x_train: torch.Tensor, y_train: torch.Tensor, epochs: int = 200):
    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.01)
    pertes = []
    modele.train()
    for _ in range(epochs):
        optimiseur.zero_grad()
        logits = modele(x_train)
        perte = critere(logits, y_train)
        perte.backward()
        optimiseur.step()
        pertes.append(perte.item())
    return pertes


def evaluer(modele: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor):
    modele.eval()
    with torch.no_grad():
        predictions = modele(x_test).argmax(dim=1)
        accuracy = (predictions == y_test).float().mean()
    return predictions, accuracy.item()


def matrice_confusion(predictions: torch.Tensor, y_test: torch.Tensor) -> torch.Tensor:
    matrice = torch.zeros(3, 3, dtype=torch.long)
    for vrai, predit in zip(y_test, predictions):
        matrice[vrai, predit] += 1
    return matrice


def predire_fleur(modele: nn.Module, scaler: StandardScaler, mesures: list[float]) -> str:
    tenseur = torch.tensor(scaler.transform([mesures]), dtype=torch.float32)
    modele.eval()
    with torch.no_grad():
        classe = modele(tenseur).argmax(dim=1).item()
    return ESPECES[classe]


def executer() -> dict:
    torch.manual_seed(42)
    x_train, x_test, y_train, y_test, scaler = charger()
    modele = construire(True)
    pertes = entrainer(modele, x_train, y_train)
    predictions, accuracy = evaluer(modele, x_test, y_test)

    lineaire = construire(False)
    entrainer(lineaire, x_train, y_train)
    _, accuracy_lineaire = evaluer(lineaire, x_test, y_test)
    return {
        "forme": tuple(x_train.shape),
        "colonnes": NOMS_COLONNES,
        "pertes": pertes,
        "accuracy": accuracy,
        "accuracy_sans_couche_cachee": accuracy_lineaire,
        "confusion": matrice_confusion(predictions, y_test),
        "nouvelle_fleur": predire_fleur(modele, scaler, [5.1, 3.5, 1.4, 0.2]),
    }


if __name__ == "__main__":
    resultat = executer()
    print(resultat["forme"], f"{resultat['accuracy']:.1%}", resultat["nouvelle_fleur"])
    print(resultat["confusion"])
