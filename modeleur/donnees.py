"""Accès aux fichiers de données du dossier `donnees/` (à la racine du programme).

Ce qu'on peut vouloir modifier sans toucher au code vit là, dans des fichiers lisibles :

* ``prenoms.txt`` : prénoms tirés au hasard (un par ligne) ;
* ``materiaux.json`` : préréglages de matériau (couleurs de peau, argile, plâtre…) ;
* ``comparaison.json`` : objets de comparaison et repères de taille.

Les clés commençant par « _ » (``_aide``) sont des commentaires et sont ignorées.
"""
from __future__ import annotations

import json
from pathlib import Path

DOSSIER = Path(__file__).resolve().parents[1] / "donnees"


def chemin(nom: str) -> Path:
    return DOSSIER / nom


def lire_json(nom: str) -> dict:
    """Contenu d'un fichier JSON de `donnees/`, sans les clés de commentaire (« _… »)."""
    with open(chemin(nom), encoding="utf-8-sig") as f:
        d = json.load(f)
    return {k: v for k, v in d.items() if not k.startswith("_")}


def lire_lignes(nom: str) -> list[str]:
    """Lignes non vides d'un fichier texte de `donnees/`, hors commentaires (« # »).
    Fichier absent ou illisible : liste vide."""
    try:
        texte = Path(nom if Path(nom).is_absolute() else chemin(nom)).read_text(encoding="utf-8-sig")
    except OSError:
        return []
    lignes = (l.strip() for l in texte.splitlines())
    return [l for l in lignes if l and not l.startswith("#")]
