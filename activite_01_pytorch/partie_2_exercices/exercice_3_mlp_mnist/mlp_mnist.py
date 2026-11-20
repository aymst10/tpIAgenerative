"""Exercice 3 : MLP sur MNIST, mini-lots et métriques."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def dossier_donnees() -> Path:
    ici = Path(__file__).resolve()
    for parent in ici.parents:
        if (parent / "data" / "MNIST").exists():
            return parent / "data"
    return ici.parent / "data"


def chargeurs(batch_train: int = 64, batch_test: int = 256):
    transform = transforms.ToTensor()
    racine = str(dossier_donnees())
    train = datasets.MNIST(racine, train=True, download=True, transform=transform)
    test = datasets.MNIST(racine, train=False, download=True, transform=transform)
    return (
        DataLoader(train, batch_size=batch_train, shuffle=True),
        DataLoader(test, batch_size=batch_test, shuffle=False),
    )


def construire() -> nn.Sequential:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def entrainer(modele: nn.Module, chargeur: DataLoader, epochs: int = 5) -> list[float]:
    critere = nn.CrossEntropyLoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.001)
    historique = []
    modele.train()
    for _ in range(epochs):
        total = 0.0
        for images, labels in chargeur:
            optimiseur.zero_grad()
            perte = critere(modele(images), labels)
            perte.backward()
            optimiseur.step()
            total += perte.item()
        historique.append(total / len(chargeur))
    return historique


def evaluer(modele: nn.Module, chargeur: DataLoader) -> dict:
    modele.eval()
    vrais, predits, images_erreur = [], [], []
    with torch.no_grad():
        for images, labels in chargeur:
            classes = modele(images).argmax(dim=1)
            masque = classes != labels
            for image, vrai, predit in zip(images[masque], labels[masque], classes[masque]):
                if len(images_erreur) < 8:
                    images_erreur.append((image.squeeze(), int(vrai), int(predit)))
            vrais.extend(labels.tolist())
            predits.extend(classes.tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        vrais, predits, average="macro", zero_division=0
    )
    return {
        "accuracy": sum(v == p for v, p in zip(vrais, predits)) / len(vrais),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": confusion_matrix(vrais, predits),
        "erreurs": images_erreur,
    }


def sauvegarder(modele: nn.Module, chemin: Path | None = None) -> Path:
    chemin = chemin or Path(__file__).resolve().parent / "mlp_mnist.pt"
    torch.save(modele.state_dict(), chemin)
    return chemin


def recharger(chemin: Path) -> nn.Module:
    modele = construire()
    modele.load_state_dict(torch.load(chemin, weights_only=True))
    modele.eval()
    return modele


def executer(epochs: int = 5) -> dict:
    torch.manual_seed(42)
    train_loader, test_loader = chargeurs()
    modele = construire()
    historique = entrainer(modele, train_loader, epochs=epochs)
    metriques = evaluer(modele, test_loader)
    chemin = sauvegarder(modele)
    recharger(chemin)
    metriques["historique"] = historique
    metriques["chemin"] = str(chemin)
    return metriques


if __name__ == "__main__":
    resultat = executer()
    print(f"accuracy {resultat['accuracy']:.2%} f1 {resultat['f1']:.3f}")
