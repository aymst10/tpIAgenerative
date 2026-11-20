"""Encodeur Transformer : projection, positions apprises, une couche, deux têtes."""

from __future__ import annotations

import torch
from torch import nn

from serie import entrainer, jeu_sinus, tester


class MiniTransformer(nn.Module):
    def __init__(self, longueur_max: int = 10) -> None:
        super().__init__()
        dimension = 16
        self.projection = nn.Linear(1, dimension)
        self.positions = nn.Embedding(longueur_max, dimension)
        couche = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=2,
            dim_feedforward=32,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(couche, num_layers=1, enable_nested_tensor=False)
        self.sortie = nn.Linear(dimension, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        index = torch.arange(x.size(1), device=x.device)
        representations = self.projection(x) + self.positions(index)
        representations = self.encoder(representations)
        return self.sortie(representations[:, -1, :])


def executer(epochs: int = 300) -> dict:
    torch.manual_seed(42)
    jeu = jeu_sinus()
    modele = MiniTransformer()
    historique = entrainer(modele, jeu["x_train"], jeu["y_train"], epochs=epochs)
    resultat = tester(modele, jeu["x_test"], jeu["y_test"])
    resultat["historique"] = historique
    resultat["y_test"] = jeu["y_test"]
    return resultat


if __name__ == "__main__":
    sortie = executer()
    print(f"Erreur de test : {sortie['erreur']:.6f}")
