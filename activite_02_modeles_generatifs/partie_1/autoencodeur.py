"""Auto-encodeur MNIST. L'espace latent à 2 dimensions se visualise dans un plan."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from donnees import appareil


class Autoencoder(nn.Module):
    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 784),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).view(-1, 1, 28, 28)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def entrainer(modele: nn.Module, chargeur: DataLoader, epochs: int = 5) -> list[float]:
    device = appareil()
    modele.to(device)
    critere = nn.MSELoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    historique = []
    modele.train()
    for _ in range(epochs):
        total = 0.0
        for images, _ in chargeur:
            images = images.to(device)
            optimiseur.zero_grad()
            perte = critere(modele(images), images)
            perte.backward()
            optimiseur.step()
            total += perte.item()
        historique.append(total / len(chargeur))
    return historique


def reconstruire(modele: nn.Module, images: torch.Tensor) -> torch.Tensor:
    modele.eval()
    with torch.no_grad():
        return modele(images.to(appareil())).cpu()


def espace_latent(modele: nn.Module, chargeur: DataLoader):
    modele.eval()
    latents, labels = [], []
    with torch.no_grad():
        for images, y in chargeur:
            latents.append(modele.encode(images.to(appareil())).cpu())
            labels.append(y)
    return torch.cat(latents), torch.cat(labels)


@torch.no_grad()
def generer_chiffre(modele: nn.Module, chargeur: DataLoader, chiffre: int) -> torch.Tensor:
    if chiffre not in range(10):
        raise ValueError("Le chiffre doit être compris entre 0 et 9.")
    device = appareil()
    modele.eval()
    somme = None
    nombre = 0
    for images, labels in chargeur:
        images = images[labels == chiffre]
        if images.shape[0] == 0:
            continue
        z = modele.encode(images.to(device))
        somme = z.sum(dim=0, keepdim=True) if somme is None else somme + z.sum(dim=0, keepdim=True)
        nombre += z.shape[0]
    if nombre == 0:
        raise ValueError(f"Aucune image du chiffre {chiffre}.")
    return modele.decode(somme / nombre).cpu()
