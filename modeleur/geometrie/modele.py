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
    from . import chaud
    with chaud.construction():         # départs à chaud entre passes, jamais d'un modèle à l'autre
        return _construire_modele(p, apercu)


def _construire_modele(p, apercu):
    t0 = time.perf_counter()
    p0 = p
    sc0 = p0.scrotum
    # cœur physique : toute la peau est physique, prépuce compris (résolu avec le sac)
    coeur_actif = sc0.present and sc0.physique and sc0.peau_unique and sc0.coeur and not apercu
    physique = p.prepuce.present and (p.prepuce.physique or coeur_actif)
    p, etat = appliquer_erection(p)        # paramètres apparents au taux d'érection demandé
    if coeur_actif and abs(etat.taux - 100.0) > 1e-9:
        p, etat = _coupler_coeur(p0, p, etat)
    elif p0.erection.couplage and p0.scrotum.present and abs(etat.taux - 100.0) > 1e-9:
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
            coeur = p.scrotum.coeur and p.scrotum.physique and not apercu
            q = p
            if coeur:                      # les rides viendront de la physique, pas d'un motif
                q = p.copie()
                q.scrotum.rides = 0.0
            nappe = construire_peau_unique(rv, pieces["scrotum"], q, apercu=apercu)
            if coeur:
                try:
                    from ..physique.sac import resimuler
                    resimuler(nappe, rv, p, chaud=vars(etat).pop("_poche_coeur", None))
                    rv.infos["coeur_tige"] = getattr(etat, "coeur", None)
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
        _prepuce_physique(p0, rv, etat, pieces["verge"], conjoint=coeur_actif)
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


def _prepuce_physique(p0, rv, etat, piece, conjoint=False):
    """Simule le manchon de peau (tige et prépuce) sur le corps de `rv` et l'ajoute à `piece`.
    `conjoint` : avec le cœur physique, la poche du sac (déjà simulée dans `piece`) est résolue
    de nouveau avec le manchon, dans le même cœur : une seule peau, contacts entre les deux."""
    from . import prepuce_physique as PP
    from .verge import PREPUCE
    if abs(etat.taux - 100.0) < 1e-9:
        rv_ref = rv
    else:                                  # dimensions de la peau : celles de l'érection complète
        q = p0.copie()
        q.erection.taux = 100.0
        q.prepuce.present = False
        rv_ref = construire_verge(q)
    from ..physique.sac import pesanteur
    commun = None
    if conjoint and "coeur_depart" in piece.infos:
        from ..physique.sac import partie_conjointe
        sac = partie_conjointe(piece, rv, p0)
        if sac is not None:
            commun = {"parties": [sac[0]], "obstacle": (rv.piece.points, rv.piece.tous_triangles()),
                      "pas": PAS_CONJOINT, "couture": sac[2], "appliquer": sac[1]}
    X, ep, muq, phi = PP.simuler(p0.prepuce, rv, rv_ref, rv.axe, obstacle=piece,
                                 pesanteur=pesanteur(p0.posture), conjoint=commun)
    if commun is not None and "resultat" in commun:
        positions, C, coeur, fait, vmax = commun["resultat"]
        commun["appliquer"](positions[0], C, coeur, fait, vmax[0])
    P, quads, muq = PP.maillage(X, ep, muq, phi, rv.axe)
    PP.corriger_contact_distal(P, quads, X, rv.infos["profil"].a_c0, piece)
    PP.ajouter(piece, P, quads, muq, PREPUCE, PP.coordonnees_materielles(X, phi))


def _coupler_coeur(p0, p, etat):
    """Cœur physique : la tige (poutre 3D, pesanteur de la posture) et la peau du sac simulée
    s'accordent. À chaque passe : verge → sac contre cette verge → poutre contre ce sac, le
    pubis et les cuisses. On s'arrête quand l'axe ne bouge plus ; les paramètres rendus sont
    ceux de la dernière verge construite (la passe finale reprend alors tout du cache)."""
    from ..physique import suivi
    from ..physique.coeur import Distance
    from ..physique.sac import pesanteur, resimuler, surface_fermee
    from ..physique.tige import Contact
    from .couplage import ecart_axes
    from .scrotum import Paroi
    g = pesanteur(p0.posture)
    passes = []
    poche = None                       # poche de la passe précédente : départ à chaud du sac
    omega, residu = 0.5, None          # sous-relaxation dynamique
    nb = PASSES_COEUR[int(np.clip(p0.scrotum.qualite, 0, 2))]
    for k in range(nb):
        suivi.signaler(passe=k + 1, passes=nb, ecart=passes[-1] if passes else None)
        rv = construire_verge(p)
        simuler_peau(rv.piece, rv.infos, etat, p)
        q = p.copie()
        q.scrotum.rides = 0.0
        nappe = construire_peau_unique(rv, construire_scrotum(p, rv.infos), q)
        resimuler(nappe, rv, p, pas=None if k == nb - 1 else 1500, chaud=poche)
        poche = nappe
        contact = Contact(Distance(*surface_fermee(nappe)), Paroi(rv.infos))
        p_n, etat_n = appliquer_erection(p0, contact3d=contact, pesanteur=g,
                                         depart=getattr(etat, "increments", None))
        ecart = max(ecart_axes(etat, etat_n), _ecart_lacet(p, p_n))
        passes.append(round(float(ecart), 4))
        etat.coeur = {"passes": passes}
        if ecart < ACCORD_COEUR:
            etat._poche_coeur = poche
            return p, etat
        if k > 0:
            # sous-relaxation (sinon tige et sac échangent leur place d'une passe à l'autre quand
            # plusieurs positions d'appui sont possibles), dynamique (Aitken, comme pour les
            # couplages fluide-structure) : le pas grandit quand l'écart diminue d'une passe à
            # l'autre, rapetisse quand il oscille
            sp, tp = etat_n.profil
            t0 = np.interp(sp, *etat.profil)
            r = tp - t0
            if residu is not None:                 # pas d'Aitken
                rp = np.interp(sp, *residu)
                dr = r - rp
                n2 = float(dr @ dr)
                if n2 > 1e-12:
                    omega = float(np.clip(-omega * float(rp @ dr) / n2, RELAX_COEUR[0],
                                          min(RELAX_COEUR[1], 1.5 * omega)))   # croissance bornée
            residu = (sp, r)
            p_n._tangage = etat_n.profil = (sp, t0 + omega * r)
            ln, lo = getattr(p_n, "_lacet", None), getattr(p, "_lacet", None)
            if ln is not None:
                y0 = 0.0 if lo is None else np.interp(ln[0], *lo)
                p_n._lacet = (ln[0], y0 + omega * (ln[1] - y0))
        p, etat = p_n, etat_n
    etat.coeur = {"passes": passes}
    etat._poche_coeur = poche
    return p, etat


def _ecart_lacet(pa, pb):
    la, lb = getattr(pa, "_lacet", None), getattr(pb, "_lacet", None)
    if la is None and lb is None:
        return 0.0
    s = (la or lb)[0]
    ya = np.zeros_like(s) if la is None else np.interp(s, la[0], la[1])
    yb = np.zeros_like(s) if lb is None else np.interp(s, lb[0], lb[1])
    return float(np.max(np.abs(ya - yb)))


PASSES_COEUR = (2, 8, 12)   # selon la qualité (brouillon, normal, fin)
ACCORD_COEUR = 0.05    # rad (≈ 3°)
RELAX_COEUR = (0.3, 0.8)   # bornes de la sous-relaxation dynamique (départ à 0,5)
PASSES_COUPLAGE = 4
PAS_CONJOINT = 3000                  # pas de la résolution conjointe sac + manchon (départ à chaud)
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
