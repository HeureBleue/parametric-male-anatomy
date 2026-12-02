"""Objets et repères de taille : rapports entre le modèle et des choses familières.

Les dimensions sont des valeurs courantes (formats normalisés, moyennes d'adultes arrondies) :
elles donnent un ordre de grandeur, pas une mesure anthropométrique précise. Aucune dépendance
graphique : la forme 3D des objets est dans `rendu/objets.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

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


def _tour(d):
    return round(math.pi * d, 1)


OBJETS: dict[str, Objet] = {
    "canette": Objet("Canette de soda 33 cl", "canette", 11.5, 6.6, 6.6, "#c8102e", _tour(6.6), 330),
    "bouteille": Objet("Bouteille d'eau 50 cl", "bouteille", 21.0, 6.5, 6.5, "#9fd3ef", _tour(6.5), 500, 0.55),
    "a4": Objet("Feuille A4 graduée", "feuille", 29.7, 21.0, 0.05, "#f4f4f0"),
    "carte": Objet("Carte bancaire", "plaque", 8.56, 5.4, 0.08, "#1f4e8c"),
    "smartphone": Objet("Smartphone", "plaque", 14.7, 7.15, 0.8, "#202226"),
    "stylo": Objet("Stylo à bille", "stylo", 14.9, 0.8, 0.8, "#f2f2f2"),
    "banane": Objet("Banane", "banane", 19.0, 3.6, 3.6, "#f1cf3b", 11.5),
    "balle": Objet("Balle de tennis", "sphere", 6.7, 6.7, 6.7, "#d7e33b", _tour(6.7), 157),
    "oeuf": Objet("Œuf de poule", "oeuf", 5.7, 4.4, 4.4, "#efe0c4", _tour(4.4), 58),
    "piece": Objet("Pièce de 1 €", "piece", 2.33, 2.33, 0.23, "#c9a227"),
}


@dataclass(frozen=True)
class Repere:
    nom: str
    grandeur: str
    valeur: float


REPERES = [
    Repere("Main adulte (poignet → bout du majeur)", "longueur", 18.5),
    Repere("Avant-bras (coude → poignet)", "longueur", 26.0),
    Repere("Empan (pouce → auriculaire écartés)", "longueur", 21.0),
    Repere("Pied adulte", "longueur", 26.0),
    Repere("Majeur", "longueur", 8.0),
    Repere("Pouce", "longueur", 6.0),
    Repere("Feuille A4 (grand côté)", "longueur", 29.7),
    Repere("Smartphone (hauteur)", "longueur", 14.7),
    Repere("Canette 33 cl (hauteur)", "longueur", 11.5),
    Repere("Carte bancaire (longueur)", "longueur", 8.56),
    Repere("Tour de poignet adulte", "circonference", 17.0),
    Repere("Tour d'une canette 33 cl", "circonference", _tour(6.6)),
    Repere("Tour d'une balle de tennis", "circonference", _tour(6.7)),
    Repere("Tour de pouce adulte", "circonference", 7.0),
    Repere("Largeur de paume adulte", "largeur", 8.5),
    Repere("Diamètre d'une canette", "largeur", 6.6),
    Repere("Largeur d'un pouce", "largeur", 2.2),
    Repere("Canette 33 cl", "volume", 330.0),
    Repere("Bouteille d'eau 50 cl", "volume", 500.0),
    Repere("Balle de tennis", "volume", 157.0),
    Repere("Œuf de poule", "volume", 58.0),
]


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
