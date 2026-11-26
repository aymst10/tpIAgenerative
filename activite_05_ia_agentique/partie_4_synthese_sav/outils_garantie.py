"""Lecture seule du registre de garantie. Le statut est calculé à la date du jour."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

REGISTRE = Path(__file__).resolve().parent / "registre_garantie.json"


def _echeance(achat: str, mois: int) -> date:
    annee, mois_achat, jour = (int(partie) for partie in achat.split("-"))
    mois_total = mois_achat - 1 + mois
    return date(annee + mois_total // 12, mois_total % 12 + 1, jour)


def consulter_garantie(serie: str, aujourdhui: date | None = None) -> str:
    """Indique si un numéro de série est encore sous garantie. Ne modifie pas le registre."""
    fiches = json.loads(REGISTRE.read_text(encoding="utf-8"))
    cle = serie.strip().upper()
    fiche = fiches.get(cle)
    if fiche is None:
        return f"Aucun appareil {cle} dans le registre de garantie."
    fin = _echeance(fiche["achat"], int(fiche["mois"]))
    moment = aujourdhui or date.today()
    if moment <= fin:
        return (
            f"Le {cle} est sous garantie jusqu'au {fin.isoformat()} "
            f"(achat le {fiche['achat']}, durée {fiche['mois']} mois)."
        )
    return f"Le {cle} n'est plus sous garantie depuis le {fin.isoformat()}."
