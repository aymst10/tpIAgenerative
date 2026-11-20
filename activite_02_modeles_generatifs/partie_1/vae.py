"""VAE MNIST : encodeur gaussien, reparameterization et perte de reconstruction + KL."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from donnees import appareil


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self.encoder(x)
        return self.fc_mu(cache), self.fc_logvar(cache)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).view(-1, 1, 28, 28)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


def vae_loss(x_hat, x, mu, logvar, beta: float = 1.0):
    reconstruction = F.binary_cross_entropy(x_hat, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction + beta * kl, reconstruction, kl


def entrainer(modele: nn.Module, chargeur: DataLoader, epochs: int = 20, beta: float = 1.0) -> list[dict]:
    device = appareil()
    modele.to(device)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    historique = []
    taille = len(chargeur.dataset)
    modele.train()
    for _ in range(epochs):
        total = rec = kl = 0.0
        for images, _ in chargeur:
            images = images.to(device)
            optimiseur.zero_grad()
            x_hat, mu, logvar = modele(images)
            perte, reconstruction, divergence = vae_loss(x_hat, images, mu, logvar, beta=beta)
            perte.backward()
            optimiseur.step()
            total += perte.item()
            rec += reconstruction.item()
            kl += divergence.item()
        historique.append({"loss": total / taille, "rec": rec / taille, "kl": kl / taille})
    return historique


def reconstruire(modele: nn.Module, images: torch.Tensor) -> torch.Tensor:
    modele.eval()
    with torch.no_grad():
        x_hat, _, _ = modele(images.to(appareil()))
    return x_hat.cpu()


def generer(modele: nn.Module, n: int = 16) -> torch.Tensor:
    modele.eval()
    with torch.no_grad():
        z = torch.randn(n, modele.fc_mu.out_features, device=appareil())
        return modele.decode(z).cpu()


def espace_latent(modele: nn.Module, chargeur: DataLoader):
    modele.eval()
    moyennes, labels = [], []
    with torch.no_grad():
        for images, y in chargeur:
            mu, _ = modele.encode(images.to(appareil()))
            moyennes.append(mu.cpu())
            labels.append(y)
    return torch.cat(moyennes), torch.cat(labels)
