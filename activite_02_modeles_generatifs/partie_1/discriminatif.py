"""Classifieur MNIST : apprend P(y|x)."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from donnees import appareil


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def entrainer(modele: nn.Module, chargeur: DataLoader, epochs: int = 3) -> list[float]:
    device = appareil()
    modele.to(device)
    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    historique = []
    modele.train()
    for _ in range(epochs):
        total = 0.0
        for images, labels in chargeur:
            images, labels = images.to(device), labels.to(device)
            optimiseur.zero_grad()
            perte = critere(modele(images), labels)
            perte.backward()
            optimiseur.step()
            total += perte.item()
        historique.append(total / len(chargeur))
    return historique


def evaluer(modele: nn.Module, chargeur: DataLoader) -> float:
    device = appareil()
    modele.eval()
    corrects = 0
    total = 0
    with torch.no_grad():
        for images, labels in chargeur:
            images, labels = images.to(device), labels.to(device)
            predits = modele(images).argmax(dim=1)
            corrects += (predits == labels).sum().item()
            total += labels.size(0)
    return corrects / total
