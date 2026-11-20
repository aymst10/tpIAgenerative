"""Chargement MNIST partagé par les trois modèles."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def appareil() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dossier_donnees() -> Path:
    ici = Path(__file__).resolve()
    for parent in ici.parents:
        if (parent / "data" / "MNIST").exists():
            return parent / "data"
    return ici.parent / "data"


def chargeurs(batch_size: int = 128):
    transform = transforms.ToTensor()
    racine = str(dossier_donnees())
    train = datasets.MNIST(racine, train=True, download=True, transform=transform)
    test = datasets.MNIST(racine, train=False, download=True, transform=transform)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )


def lot_exemples(chargeur: DataLoader, n: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    images, labels = next(iter(chargeur))
    return images[:n], labels[:n]
