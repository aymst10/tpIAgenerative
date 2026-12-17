"""Chemins et constantes du fine-tuning de classification."""

from pathlib import Path

import torch

ACTIVITE = Path(__file__).resolve().parents[1]
DONNEES = ACTIVITE / "donnees"
SORTIES = ACTIVITE / "sorties"
ADAPTATEUR = SORTIES / "adaptateur"
FUSIONNE = SORTIES / "modele_fusionne"
CHECKPOINTS = SORTIES / "checkpoints"

TRAIN = DONNEES / "train.jsonl"
VALIDATION = DONNEES / "validation.jsonl"

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
CLES = ["categorie", "priorite", "bloquant"]

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda" and torch.cuda.is_bf16_supported():
    dtype = torch.bfloat16
else:
    dtype = torch.float32
