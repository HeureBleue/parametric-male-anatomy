"""Objets et repères de taille : rapports entre le modèle et des choses familières.

Les objets et les repères sont dans donnees/comparaison.json. Les dimensions sont des valeurs courantes (formats normalisés, moyennes d'adultes arrondies) :
elles donnent un ordre de grandeur, pas une mesure anthropométrique précise. Aucune dépendance
graphique : la forme 3D des objets est dans `rendu/objets.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .donnees import lire_json

# grandeurs comparées et mesure du modèle correspondante
GRANDEURS = {
    "longueur": ("Longueur à la règle", "Longueur à la règle (pubis → pointe)", "cm"),
    "circonference": ("Circonférence", "Circonférence plan intermédiaire", "cm"),
    "largeur": ("Largeur", "w_i · largeur", "cm"),
    "volume": ("Volume", "Volume de la tige et du gland", "ml"),
}


@dataclass(frozen=True)
class Objet:
    """Objet posé à côté du modèle. Dimensions en cm : `longueur` le long de son grand axe,
    `largeur` et `epaisseur` en travers ; `forme` choisit le maillage (rendu/objets.py)."""
    nom: str
    forme: str
    longueur: float
    largeur: float
    epaisseur: float
    couleur: str
    circonference: float | None = None
    volume: float | None = None          # ml
    opacite: float = 1.0

    def grandeurs(self) -> dict[str, float]:
        """Valeurs de l'objet comparables à celles du modèle."""
        g = {"longueur": self.longueur, "largeur": self.largeur}
        if self.circonference:
            g["circonference"] = self.circonference
        if self.volume:
            g["volume"] = self.volume
        return g


def _charger_objets() -> dict[str, Objet]:
    return {cle: Objet(**o) for cle, o in lire_json("comparaison.json").get("objets", {}).items()}


OBJETS: dict[str, Objet] = _charger_objets()   # donnees/comparaison.json


@dataclass(frozen=True)
class Repere:
    nom: str
    grandeur: str
    valeur: float


REPERES = [Repere(**r) for r in lire_json("comparaison.json").get("reperes", [])]   # donnees/comparaison.json


def valeurs_modele(mesures: dict) -> dict[str, float]:
    """Grandeurs du modèle (celles qui existent dans ses mesures)."""
    v = {}
    for g, (_, cle, _) in GRANDEURS.items():
        x = mesures.get(cle)
        if isinstance(x, (int, float)) and math.isfinite(x) and x > 0:
            v[g] = float(x)
    return v


def rapports_reperes(mesures: dict) -> dict[str, list[tuple[Repere, float]]]:
    """Pour chaque grandeur du modèle : [(repère, rapport modèle / repère)], du plus proche de 1
    au plus éloigné."""
    v = valeurs_modele(mesures)
    sortie = {}
    for g, x in v.items():
        lignes = [(r, x / r.valeur) for r in REPERES if r.grandeur == g]
        lignes.sort(key=lambda t: abs(math.log(t[1])))
        sortie[g] = lignes
    return sortie


def rapports_objet(mesures: dict, cle: str) -> list[tuple[str, float, float, float]]:
    """Rapports avec un objet : [(grandeur, valeur du modèle, valeur de l'objet, rapport)]."""
    obj = OBJETS.get(cle)
    if obj is None:
        return []
    v = valeurs_modele(mesures)
    return [(g, v[g], o, v[g] / o) for g, o in obj.grandeurs().items() if g in v and o > 0]
