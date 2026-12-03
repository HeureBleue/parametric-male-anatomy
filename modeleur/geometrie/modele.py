"""Assemblage du modèle complet à partir des paramètres.

Point d'entrée unique du moteur géométrique : `construire_modele(parametres)`.
Aucune dépendance à l'interface ni au rendu : utilisable en script, en test ou en
traitement par lots.
"""
from __future__ import annotations

import time

import numpy as np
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
    p0 = p
    physique = p.prepuce.present and p.prepuce.physique
    p, etat = appliquer_erection(p)        # paramètres apparents au taux d'érection demandé
    if p0.erection.couplage and p0.scrotum.present and abs(etat.taux - 100.0) > 1e-9:
        p, etat = _coupler(p0, p, etat, apercu)
    if physique:                           # le corps d'abord, sans prépuce ; la peau ensuite
        p = p.copie()
        p.prepuce.present = False
    rv = construire_verge(p)
    peau = simuler_peau(rv.piece, rv.infos, etat, p, apercu=apercu)
    if peau is not None:
        rv.infos["peau_simulee"] = peau
    pieces = {"verge": rv.piece}
    if p.scrotum.present:
        pieces["scrotum"] = construire_scrotum(p, rv.infos, apercu=apercu)
        if p.scrotum.peau_unique:
            coeur = p.scrotum.coeur and not apercu
            q = p
            if coeur:                      # les rides viendront de la physique, pas d'un motif
                q = p.copie()
                q.scrotum.rides = 0.0
            nappe = construire_peau_unique(rv, pieces["scrotum"], q, apercu=apercu)
            if coeur:
                try:
                    from ..physique.sac import resimuler
                    resimuler(nappe, rv, p)
                except (ImportError, FloatingPointError, RuntimeError) as erreur:
                    rv.remarques.append(tr("Cœur physique indisponible, ancien scrotum affiché. {erreur}",
                                           erreur=erreur))
                    nappe = construire_peau_unique(rv, pieces["scrotum"], p, apercu=apercu)
            pieces = {"verge": nappe}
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
    if physique:
        _prepuce_physique(p0, rv, etat, pieces["verge"])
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


def _prepuce_physique(p0, rv, etat, piece):
    """Simule le manchon de peau du prépuce sur le corps de `rv` et l'ajoute à `piece`."""
    from . import prepuce_physique as PP
    from .verge import PREPUCE
    if abs(etat.taux - 100.0) < 1e-9:
        rv_ref = rv
    else:                                  # dimensions de la peau : celles de l'érection complète
        q = p0.copie()
        q.erection.taux = 100.0
        q.prepuce.present = False
        rv_ref = construire_verge(q)
    X, ep, muq, phi = PP.simuler(p0.prepuce, rv, rv_ref, rv.axe)
    P, quads, muq = PP.maillage(X, ep, muq, phi, rv.axe)
    PP.corriger_contact_distal(P, quads, X, rv.infos["profil"].a_c0, piece)
    PP.ajouter(piece, P, quads, muq, PREPUCE)


PASSES_COUPLAGE = 4
ACCORD = 0.01          # rad : l'axe ne bouge plus d'une passe à l'autre
FONDU_COUPLAGE = (100.0, 90.0)   # % : la forme à 100 % est celle des paramètres (équilibrée contre
                                 # le sac estimé) ; le couplage s'installe progressivement en dessous


def _coupler(p0, p, etat, apercu):
    """Verge posée sur le scrotum simulé : alterne poutre (contre la silhouette du sac de la
    passe précédente) et sac (qui se déforme sous la verge), jusqu'à l'accord (couplage.py)."""
    from .couplage import Silhouette, ecart_axes, melanger
    p_estime, etat_estime = p, etat
    for _ in range(2 if apercu else PASSES_COUPLAGE):
        rv = construire_verge(p)
        sac = construire_scrotum(p, rv.infos, apercu=apercu)
        demi = 0.5 * max(p.largeurs.proximale, p.largeurs.intermediaire, p.largeurs.distale)
        p_n, etat_n = appliquer_erection(p0, Silhouette(sac, demi))
        ecart = ecart_axes(etat, etat_n)
        p, etat = p_n, etat_n
        if ecart < ACCORD:
            break
    w = float(np.clip((FONDU_COUPLAGE[0] - etat.taux) / (FONDU_COUPLAGE[0] - FONDU_COUPLAGE[1]), 0.0, 1.0))
    if w < 1.0:
        p, etat = melanger(p_estime, etat_estime, p, etat, w)
    return p, etat
