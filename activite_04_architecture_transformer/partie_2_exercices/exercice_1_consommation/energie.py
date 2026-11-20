"""Exercice 1 : 24 heures de puissance pour prédire l'heure suivante."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class EnergyTransformer(nn.Module):
    def __init__(self, longueur: int = 24) -> None:
        super().__init__()
        self.projection = nn.Linear(1, 32)
        self.positions = nn.Embedding(longueur, 32)
        couche = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(couche, num_layers=2, enable_nested_tensor=False)
        self.sortie = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        index = torch.arange(x.size(1), device=x.device)
        h = self.projection(x) + self.positions(index)
        h = self.encoder(h)
        return self.sortie(h[:, -1, :])


def chemin_fichier() -> Path:
    ici = Path(__file__).resolve()
    candidats = [
        ici.parent / "household_power_consumption.txt",
        ici.parents[3] / "household_power_consumption.txt",
        Path(r"C:\Users\lenovo\AppData\Local\Temp\household_power_consumption.txt"),
    ]
    for candidat in candidats:
        if candidat.exists():
            return candidat
    raise FileNotFoundError("Placez household_power_consumption.txt à côté de energie.py.")


def preparer(chemin: Path | None = None):
    df = pd.read_csv(chemin or chemin_fichier(), sep=";", na_values=["?"], low_memory=False)
    dates = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    puissance = pd.to_numeric(df["Global_active_power"], errors="coerce")
    puissance.index = pd.DatetimeIndex(dates)
    horaire = puissance.resample("h").agg(["mean", "count"])
    serie = horaire["mean"].where(horaire["count"] >= 45)

    n = len(serie)
    fin_train = int(0.70 * n)
    fin_val = int(0.85 * n)
    moyenne = serie.iloc[:fin_train].mean()
    ecart = serie.iloc[:fin_train].std()
    valeurs = ((serie - moyenne) / ecart).to_numpy()

    entrees, cibles, index_cibles = [], [], []
    for i in range(24, n):
        sequence = valeurs[i - 24 : i]
        cible = valeurs[i]
        if np.isfinite(sequence).all() and np.isfinite(cible):
            entrees.append(sequence)
            cibles.append(cible)
            index_cibles.append(i)

    x = torch.tensor(np.array(entrees), dtype=torch.float32)
    y = torch.tensor(np.array(cibles), dtype=torch.float32).unsqueeze(1)
    index = torch.tensor(index_cibles)
    groupes = {
        "train": index < fin_train,
        "val": (index >= fin_train) & (index < fin_val),
        "test": index >= fin_val,
    }
    return x, y, groupes, float(moyenne), float(ecart)


def _lot(x, y, masque, batch_size: int, melanger: bool) -> DataLoader:
    return DataLoader(TensorDataset(x[masque], y[masque]), batch_size=batch_size, shuffle=melanger)


def entrainer(modele: EnergyTransformer, x, y, groupes, epochs: int = 20) -> list[float]:
    critere = nn.MSELoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.001)
    train = _lot(x, y, groupes["train"], 128, True)
    val_x, val_y = x[groupes["val"]], y[groupes["val"]]
    meilleure = float("inf")
    meilleur_etat = None
    historique = []
    for _ in range(epochs):
        modele.train()
        for lot_x, lot_y in train:
            optimiseur.zero_grad()
            perte = critere(modele(lot_x), lot_y)
            perte.backward()
            optimiseur.step()
        modele.eval()
        with torch.no_grad():
            perte_val = critere(modele(val_x), val_y).item()
        historique.append(perte_val)
        if perte_val < meilleure:
            meilleure = perte_val
            meilleur_etat = {cle: valeur.detach().clone() for cle, valeur in modele.state_dict().items()}
    if meilleur_etat is not None:
        modele.load_state_dict(meilleur_etat)
    return historique


def _denormaliser(valeur: torch.Tensor, moyenne: float, ecart: float) -> torch.Tensor:
    return valeur * ecart + moyenne


def evaluer(modele: EnergyTransformer, x, y, groupes, moyenne: float, ecart: float) -> dict:
    modele.eval()
    test_x, test_y = x[groupes["test"]], y[groupes["test"]]
    with torch.no_grad():
        pred = modele(test_x)
    pred_kw = _denormaliser(pred, moyenne, ecart).view(-1)
    reel_kw = _denormaliser(test_y, moyenne, ecart).view(-1)
    persistance = _denormaliser(test_x[:, -1], moyenne, ecart)
    journalier = _denormaliser(test_x[:, 0], moyenne, ecart)

    def mae(a, b):
        return (a - b).abs().mean().item()

    def rmse(a, b):
        return torch.sqrt(((a - b) ** 2).mean()).item()

    return {
        "mae": mae(pred_kw, reel_kw),
        "rmse": rmse(pred_kw, reel_kw),
        "mae_persistance": mae(persistance, reel_kw),
        "mae_journalier": mae(journalier, reel_kw),
        "reel": reel_kw[: 24 * 7].cpu(),
        "prediction": pred_kw[: 24 * 7].cpu(),
    }


def executer(epochs: int = 20) -> dict:
    torch.manual_seed(42)
    x, y, groupes, moyenne, ecart = preparer()
    modele = EnergyTransformer()
    historique = entrainer(modele, x, y, groupes, epochs=epochs)
    metriques = evaluer(modele, x, y, groupes, moyenne, ecart)
    metriques["validation"] = historique
    return metriques


if __name__ == "__main__":
    print({k: v for k, v in executer(epochs=1).items() if k not in {"reel", "prediction", "validation"}})
