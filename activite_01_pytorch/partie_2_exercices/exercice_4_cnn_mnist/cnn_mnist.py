"""Exercice 4 : CNN MNIST. Deux convolutions, puis 32 x 7 x 7 vers 10 classes."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from pathlib import Path


def dossier_donnees() -> Path:
    ici = Path(__file__).resolve()
    for parent in ici.parents:
        if (parent / "data" / "MNIST").exists():
            return parent / "data"
    return ici.parent / "data"


def appareil() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chargeurs():
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    racine = str(dossier_donnees())
    train = datasets.MNIST(racine, train=True, download=True, transform=transform)
    test = datasets.MNIST(racine, train=False, download=True, transform=transform)
    return (
        train,
        DataLoader(train, batch_size=64, shuffle=True),
        DataLoader(test, batch_size=256, shuffle=False),
    )


class MNISTClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def entrainer(modele: nn.Module, chargeur: DataLoader, taille: int, epochs: int = 3) -> list[float]:
    device = appareil()
    modele.to(device)
    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.001)
    historique = []
    for _ in range(epochs):
        modele.train()
        total = 0.0
        for images, labels in chargeur:
            images, labels = images.to(device), labels.to(device)
            optimiseur.zero_grad()
            perte = critere(modele(images), labels)
            perte.backward()
            optimiseur.step()
            total += perte.item() * images.size(0)
        historique.append(total / taille)
    return historique


def evaluer(modele: nn.Module, chargeur: DataLoader) -> float:
    device = appareil()
    modele.eval()
    corrects = 0
    total = 0
    with torch.no_grad():
        for images, labels in chargeur:
            images, labels = images.to(device), labels.to(device)
            predictions = modele(images).argmax(dim=1)
            corrects += (predictions == labels).sum().item()
            total += labels.size(0)
    return corrects / total


def executer(epochs: int = 3) -> dict:
    torch.manual_seed(42)
    train, train_loader, test_loader = chargeurs()
    modele = MNISTClassifier()
    images, _ = next(iter(train_loader))
    with torch.no_grad():
        sortie = modele(images.to(appareil()))
    historique = entrainer(modele, train_loader, len(train), epochs=epochs)
    return {
        "forme_lot": tuple(images.shape),
        "forme_sortie": tuple(sortie.shape),
        "historique": historique,
        "accuracy": evaluer(modele, test_loader),
    }


if __name__ == "__main__":
    print(executer())
