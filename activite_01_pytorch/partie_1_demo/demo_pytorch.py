"""Démo PyTorch : tenseurs, autograd, module et boucle d'apprentissage."""

from __future__ import annotations

import torch
from torch import nn


def appareil() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def exemple_tenseurs() -> dict:
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.ones(2, 2)
    return {
        "a": a,
        "somme": a + b,
        "forme": tuple(a.shape),
        "moyenne": a.mean().item(),
        "appareil": str(a.to(appareil()).device),
    }


def exemple_autograd() -> float:
    x = torch.tensor(3.0, requires_grad=True)
    y = x**2 + 2 * x
    y.backward()
    return x.grad.item()


class PetitReseau(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.couches = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.couches(x)


def entrainer_regression(epochs: int = 200) -> dict:
    """Apprend y = 2x + 1 à partir d'observations bruitées."""
    torch.manual_seed(42)
    x = torch.linspace(-2, 2, 80).unsqueeze(1)
    y = 2 * x + 1 + 0.15 * torch.randn_like(x)

    modele = PetitReseau()
    critere = nn.MSELoss()
    optimiseur = torch.optim.SGD(modele.parameters(), lr=0.05)
    historique = []

    modele.train()
    for _ in range(epochs):
        optimiseur.zero_grad()
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()
        historique.append(perte.item())

    modele.eval()
    with torch.no_grad():
        prediction = modele(torch.tensor([[1.5]])).item()
    return {"historique": historique, "prediction_x_1_5": prediction, "cible": 2 * 1.5 + 1}


class ClassifieurJouet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.couches = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.couches(x)


def entrainer_classification(epochs: int = 150) -> dict:
    torch.manual_seed(42)
    classe_0 = torch.randn(60, 2) + torch.tensor([-1.5, -1.5])
    classe_1 = torch.randn(60, 2) + torch.tensor([1.5, 1.5])
    x = torch.cat([classe_0, classe_1])
    y = torch.cat([torch.zeros(60), torch.ones(60)]).long()

    modele = ClassifieurJouet()
    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.05)

    modele.train()
    for _ in range(epochs):
        optimiseur.zero_grad()
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()

    modele.eval()
    with torch.no_grad():
        predits = modele(x).argmax(dim=1)
        accuracy = (predits == y).float().mean().item()
    return {"accuracy": accuracy, "perte_finale": perte.item()}


def sauvegarder_et_recharger(chemin: str = "demo_reseau.pt") -> bool:
    modele = PetitReseau()
    torch.save(modele.state_dict(), chemin)
    copie = PetitReseau()
    copie.load_state_dict(torch.load(chemin, weights_only=True))
    return True


if __name__ == "__main__":
    print(exemple_tenseurs())
    print("gradient de x^2 + 2x en x=3 :", exemple_autograd())
    print(entrainer_regression())
    print(entrainer_classification())
