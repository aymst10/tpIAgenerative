"""RNN : mémoire récurrente de 16 nombres, prédiction à partir des 10 dernières valeurs."""

from __future__ import annotations

import torch
from torch import nn

from serie import entrainer, jeu_sinus, tester


class SimpleRNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=16, batch_first=True)
        self.sortie = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        etats, _ = self.rnn(x)
        return self.sortie(etats[:, -1, :])


def executer(epochs: int = 300) -> dict:
    torch.manual_seed(42)
    jeu = jeu_sinus()
    modele = SimpleRNN()
    historique = entrainer(modele, jeu["x_train"], jeu["y_train"], epochs=epochs)
    resultat = tester(modele, jeu["x_test"], jeu["y_test"])
    resultat["historique"] = historique
    resultat["y_test"] = jeu["y_test"]
    return resultat


if __name__ == "__main__":
    sortie = executer()
    print(f"Erreur de test : {sortie['erreur']:.6f}")
