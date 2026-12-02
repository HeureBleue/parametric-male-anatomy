"""Assemblage du modèle complet à partir des paramètres.

Point d'entrée unique du moteur géométrique : `construire_modele(parametres)`.
Aucune dépendance à l'interface ni au rendu : utilisable en script, en test ou en
traitement par lots.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .anatomie import construire_anatomie
from ..i18n import tr
from .erection import appliquer_erection
from .maillage import Piece, aire_volume
from .enveloppe import raccorder
from .peau_simulee import simuler_peau
from .peau_unique import construire_peau_unique
from .scrotum import construire_scrotum, ecarter_de_la_verge
from .verge import construire_verge


@dataclass
class Modele:
    pieces: dict[str, Piece]
    axe: object
    mesures: dict = field(default_factory=dict)
    remarques: list = field(default_factory=list)
    duree_ms: float = 0.0
    reperes: dict = field(default_factory=dict)   # plans et constructions du schéma (affichage)
    contexte: dict = field(default_factory=dict, repr=False)   # paramètres, profil : anatomie à la demande
    _anatomie: dict | None = field(default=None, repr=False)

    def anatomie(self) -> dict:
        """Organes internes (calculés à la première demande, puis gardés)."""
        if self._anatomie is None:
            c = self.contexte
            self._anatomie = construire_anatomie(c["parametres"], c["profil"], self.axe, c["f"]) if c else {}
        return self._anatomie

    @property
    def nb_sommets(self):
        return sum(p.nb_sommets for p in self.pieces.values())

    @property
    def nb_faces(self):
        return sum(p.nb_faces for p in self.pieces.values())

    def signature_topologie(self):
        """Change seulement si le nombre ou l'organisation des sommets change."""
        return tuple((n, p.nb_sommets, p.nb_faces, id(p.triangles) if p.nom == "peau_continue" else 0)
                     for n, p in self.pieces.items())


def construire_modele(p, apercu=False) -> Modele:
    """`apercu` : reconstruction rapide pendant le glissement d'un curseur (scrotum)."""
    t0 = time.perf_counter()
    p, etat = appliquer_erection(p)        # paramètres apparents au taux d'érection demandé
    rv = construire_verge(p)
    peau = simuler_peau(rv.piece, rv.infos, etat, p, apercu=apercu)
    if peau is not None:
        rv.infos["peau_simulee"] = peau
    pieces = {"verge": rv.piece}
    if p.scrotum.present:
        pieces["scrotum"] = construire_scrotum(p, rv.infos, apercu=apercu)
        if p.scrotum.peau_unique:
            pieces = {"verge": construire_peau_unique(rv, pieces["scrotum"], p, apercu=apercu)}
            rv.infos["reperes"]["surface_parametrique"] = rv.piece
        else:
            ecarter_de_la_verge(pieces["scrotum"], rv.piece)
        if p.prepuce.peau_continue and "scrotum" in pieces:
            racine = min(0.55 * p.axe.longueur_proximale, 2.0)
            try:
                peau = raccorder(rv.piece, pieces["scrotum"], rv.axe, racine)
            except (ImportError, ValueError) as erreur:
                rv.remarques.append(tr("Peau continue indisponible, pièces séparées affichées. {erreur}", erreur=erreur))
            else:
                pieces = {"verge": peau}
                rv.infos["reperes"]["surface_parametrique"] = rv.piece
    mesures = dict(rv.mesures)
    mesures["Érection : pression intracaverneuse (mmHg)"] = etat.pression
    mesures["Érection : rigidité relative (%)"] = 100.0 * etat.rigidite
    for nom, piece in pieces.items():
        aire, volume = aire_volume(piece)
        mesures[f"Aire ({piece.nom})"] = aire
        mesures[f"Volume fermé ({piece.nom})"] = volume
    return Modele(pieces, rv.axe, mesures, rv.remarques, (time.perf_counter() - t0) * 1000.0,
                  rv.infos.get("reperes", {}),
                  {"parametres": p.copie(), "profil": rv.infos["profil"], "f": rv.infos["f"], "erection": etat})
