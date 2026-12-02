"""Veines superficielles : réseau ramifié généré par croissance aléatoire reproductible.

Anatomie retenue
----------------
Le sang veineux superficiel de la tige revient vers la base : les petites veines de la
peau (dorsolatérales, latérales, circonflexes) se rejoignent en vaisseaux de plus en plus
gros qui se jettent dans la veine dorsale superficielle, puis, au pubis, dans les veines
honteuses externes (le plus souvent à gauche). Les veines profondes (veine dorsale
profonde sous le fascia de Buck, artères dorsales) ne se voient pas : on ne les modélise
pas. On construit donc un arbre dont la racine est à la base :

* veine dorsale superficielle : à la racine elle est inclinée d'un côté (vers la veine
  honteuse externe gauche trois fois sur quatre), rejoint la ligne médiane du dos en 1 à
  2 cm, la suit sur l'essentiel de la tige, et ne se divise qu'à l'approche du gland en deux
  veines dorsolatérales (qui, dans le sens du sang, la forment). Variante « dédoublée » :
  division près de la base, deux veines dorsolatérales le long du dos ;
* troncs latéraux (0 à 4) : partent de la base sur les flancs ;
* affluents : chaque vaisseau peut se diviser en avançant. La branche fille part en oblique
  et tend à faire le tour de la tige (trajet des veines circonflexes) ; elle s'arrête en
  atteignant la ligne médiane ventrale (corps spongieux), en rejoignant une autre veine
  (anastomose), en devenant trop fine ou en arrivant au sillon du gland.

Croissance (marche aléatoire dirigée)
-------------------------------------
On travaille sur la surface déroulée : abscisse a le long de l'axe, angle φ autour
(φ = 0 dorsal), avec la métrique ds² = da² + (ρ dφ)². Un vaisseau avance par pas h ; sa
direction β (0 : vers la pointe, ±π/2 : autour de la tige) suit un processus
d'Ornstein-Uhlenbeck :

    β ← β + κ (β_cible − β) h + σ √h · N(0, 1)

(σ croît avec la sinuosité). À chaque pas, il se divise avec la probabilité λ_g · h (taux
par centimètre, décroissant avec la génération g). Les rayons suivent la loi de Murray,
r_parent³ = r_fille³ + r_continuation³, et décroissent doucement le long d'un vaisseau.

Rendu sur la surface
--------------------
Une veine est un tube sous la peau : elle soulève la surface d'une bosse lisse à support
compact, h · (1 − u²)³ avec u = d / w, d étant la distance sur la surface. Plus la veine est
profonde, plus la bosse est large et basse. La même distance donne la visibilité (teinte
bleutée vue à travers la peau, utilisée par le rendu). Les veines se combinent par maximum.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.spatial import cKDTree

from . import fonctions as F

PAS = 0.04            # cm
RAYON_MIN = 0.03      # cm : en dessous, la veine n'est plus visible


DEUX_PI = 2.0 * math.pi


def _angle(x):
    """Angle ramené dans [−π, π[ (flottants Python : la croissance est une boucle scalaire)."""
    return (x + math.pi) % DEUX_PI - math.pi


class Vaisseau:
    __slots__ = ("a", "phi", "beta", "r", "gen", "ident", "parent", "cible", "a_div", "taper", "cote",
                 "points")

    def __init__(self, a, phi, beta, r, gen, ident, parent, cible, taper, cote, a_div=None):
        self.a, self.phi, self.beta, self.r = a, phi, beta, r
        self.gen, self.ident, self.parent = gen, ident, parent
        self.cible, self.taper, self.cote, self.a_div = cible, taper, cote, a_div
        self.points = []


_CACHE: dict = {}


def generer_reseau(d, rayon_moyen, a_deb, a_fin):
    """Réseau de veines : liste de tableaux (n, 4) = (a, φ, rayon du vaisseau, identifiant).

    `d` : réglages « détails » ; `rayon_moyen` : (a₀, pas, valeurs) rayon moyen de la tige
    en fonction de a (métrique du plan déroulé). Déterministe pour une graine donnée ; le
    dernier résultat est gardé en cache.
    """
    from dataclasses import astuple
    cle = (astuple(d), round(a_deb, 4), round(a_fin, 4), rayon_moyen[0], rayon_moyen[1],
           np.round(rayon_moyen[2], 3).tobytes())
    if _CACHE.get("cle") == cle:
        return _CACHE["reseau"]
    reseau = _generer(d, rayon_moyen, a_deb, a_fin)
    _CACHE.update(cle=cle, reseau=reseau)
    return reseau


def _generer(d, rayon_moyen, a_deb, a_fin, journal=None):
    """`journal` (liste, facultatif) reçoit chaque division : (type, génération de la fille,
    rayon du parent avant, rayon du parent après, rayon de la fille, abscisse a)."""
    rng = np.random.default_rng(int(d.veines_graine))
    longueur = a_fin - a_deb
    if not d.veines or longueur < 1.0:
        return []
    a0_r, pas_r, val_r = rayon_moyen
    val_r = [float(x) for x in val_r]
    n_r = len(val_r) - 1

    def rho(a):
        i = int((a - a0_r) / pas_r)
        return val_r[min(max(i, 0), n_r)]

    # tirages faits par paquets (une seule source aléatoire, consommée dans un ordre fixe)
    bruit = rng.normal(size=40000).tolist()
    unif = rng.random(size=40000).tolist()
    ib = [0, 0]

    def normal():
        ib[0] += 1
        return bruit[ib[0] % 40000]

    def uniforme(lo=0.0, hi=1.0):
        ib[1] += 1
        return lo + (hi - lo) * unif[ib[1] % 40000]

    r0 = 0.5 * d.veines_calibre
    sig = (0.2 + 1.2 * d.veines_sinuosite) * math.sqrt(PAS)
    taux = (0.35 + 1.6 * d.veines_ramification) * PAS          # divisions par pas (génération 0)
    etal = d.veines_etalement
    file, fini = [], []
    ident = itertools.count()

    # veine dorsale superficielle ; à la racine, côté gauche du sujet (φ < 0) trois fois sur quatre
    cote = -1.0 if uniforme() < 0.75 else 1.0
    if d.veines_dorsale_double:
        # variante : division près de la base, deux veines dorsolatérales le long du dos
        a_div = a_deb + uniforme(0.08, 0.4) * longueur
        phi0, cible0 = cote * uniforme(0.05, 0.22), cote * uniforme(0.35, 0.6)
    else:
        # cas habituel : veine médiane, divisée seulement à l'approche du gland
        a_div = a_deb + uniforme(0.62, 0.86) * longueur
        phi0, cible0 = cote * uniforme(0.3, 0.55), cote * uniforme(0.0, 0.06)
    file.append(Vaisseau(a_deb - 0.2, phi0, 0.0, r0, 0, next(ident), -1, cible0, uniforme(25, 45), cote,
                         a_div))
    for k in range(int(d.veines_laterales)):
        c = 1.0 if k % 2 == 0 else -1.0
        if uniforme() < 0.3:
            c = -c
        file.append(Vaisseau(a_deb - 0.2 + uniforme(0.0, 0.08) * longueur, c * uniforme(1.0, 2.0),
                             c * uniforme(-0.3, 0.25), r0 * uniforme(0.55, 0.8), 1, next(ident), -1,
                             c * uniforme(-0.2, 0.4), uniforme(8, 16), c))

    grille: dict = {}          # hachage spatial (a, s = φ·r̄) → [(a, φ, r, ident)]
    r_moy = rho(a_deb + 0.5 * longueur)
    cellule = 0.3

    def proche(v):
        """Autre veine (hors parent et soi) à moins de r + r' : anastomose."""
        a, phi = v.a, v.phi
        ia, isg = int(a // cellule), int(phi * r_moy // cellule)
        for dda in (-1, 0, 1):
            for dds in (-1, 0, 1):
                for (a2, p2, r2, i2) in grille.get((ia + dda, isg + dds), ()):
                    if i2 == v.ident or i2 == v.parent:
                        continue
                    if math.hypot(a - a2, _angle(phi - p2) * r_moy) < 0.6 * (v.r + r2) + 0.02:
                        return True
        return False

    while file:
        v = file.pop(0)
        n_pas = 0
        attenuation = math.exp(-PAS / v.taper)
        while True:
            # direction : rappel vers la direction cible, plus bruit
            if v.gen == 0:          # veines dorsales : rappel vers leur bande dorsolatérale
                b_cible = min(max(-1.6 * _angle(v.phi - v.cible), -0.5), 0.5)
            else:
                b_cible = v.cible
            beta = v.beta + 1.5 * (b_cible - v.beta) * PAS + sig * normal()
            v.beta = beta = min(max(beta, -1.35), 1.35)
            v.phi = _angle(v.phi + PAS * math.sin(beta) / max(rho(v.a), 0.3))
            v.a += PAS * math.cos(beta)
            v.r *= attenuation
            v.points.append((v.a, v.phi, v.r))
            n_pas += 1
            if n_pas % 3 == 0 and v.a > a_deb:
                cle = (int(v.a // cellule), int(v.phi * r_moy // cellule))
                grille.setdefault(cle, []).append((v.a, v.phi, v.r, v.ident))
            # division de la veine dorsale en deux veines dorsolatérales, qui s'écartent
            if v.a_div is not None and v.a >= v.a_div:
                r_f = v.r * uniforme(0.75, 0.85)
                r_av = v.r
                v.r = max((v.r**3 - r_f**3) ** (1 / 3), 0.7 * r_f)
                if journal is not None:
                    journal.append(("dorsale", 0, r_av, v.r, r_f, v.a))
                v.cible = v.cote * uniforme(0.35, 0.6)
                autre = -v.cote
                file.append(Vaisseau(v.a, v.phi, autre * uniforme(0.3, 0.6), r_f, 0, next(ident), v.ident,
                                     autre * uniforme(0.3, 0.55), uniforme(20, 35), autre))
                v.a_div = None
            # affluents
            g = v.gen
            if g < 4 and v.r > 2.2 * RAYON_MIN and v.a > a_deb + 0.3 and uniforme() < taux / (1.0 + 0.6 * g):
                r_f = v.r * uniforme(0.45, 0.8)
                r_av = v.r
                v.r = (v.r**3 - r_f**3) ** (1 / 3)          # loi de Murray : r³ = r₁³ + r₂³
                if journal is not None:
                    journal.append(("affluent", g + 1, r_av, v.r, r_f, v.a))
                # côté : surtout en s'éloignant de la ligne médiane dorsale
                c = 1.0 if v.phi >= 0 else -1.0
                if uniforme() < 0.3:
                    c = -c
                angle = c * uniforme(0.45, 1.1) * (0.6 + 0.8 * etal)
                cible = c * (0.25 + 0.95 * etal) * uniforme(0.6, 1.3)
                file.append(Vaisseau(v.a, v.phi, min(max(beta + angle, -1.35), 1.35), r_f, g + 1, next(ident),
                                     v.ident, cible, uniforme(4.0, 9.0), c))
            # arrêts
            if v.a >= a_fin or v.r < RAYON_MIN or n_pas > 4000:
                break
            if g > 0 and abs(_angle(v.phi - math.pi)) < 0.12:
                break                                   # ligne médiane ventrale : corps spongieux
            if g > 0 and n_pas > 15 and n_pas % 3 == 0 and proche(v):
                break                                   # anastomose avec une autre veine
        if len(v.points) >= 3:
            P = np.array(v.points)
            if P[-1, 0] < a_fin - 0.05:                 # effilement au bout libre
                s = np.arange(len(P))[::-1] * PAS
                P[:, 2] *= F.rampe(s, 0.0, 0.5)
            fini.append(np.column_stack([P, np.full(len(P), v.ident)]))
    return fini


def relief(reseau, a_v, phi_v, rho_v, d, a_deb, a_fin):
    """Déplacement normal (cm) et visibilité (0–1) de chaque sommet.

    a_v, phi_v, rho_v : abscisse, angle et rayon des sommets concernés.
    """
    n = len(a_v)
    depl, vis = np.zeros(n), np.zeros(n)
    if not reseau or n == 0:
        return depl, vis
    P = np.concatenate(reseau)
    P = P[P[:, 2] > 0.2 * RAYON_MIN]
    if len(P) == 0:
        return depl, vis
    r0 = 0.5 * d.veines_calibre
    prof = d.veines_profondeur
    # apparition à la base (la veine plonge dans le tissu pubien) et disparition au sillon
    entree = F.rampe(P[:, 0], a_deb - 0.1, a_deb + 0.6) * (1.0 - F.rampe(P[:, 0], a_fin - 0.5, a_fin))
    rr = P[:, 2] / r0
    h = d.veines_saillie * np.power(np.clip(rr, 0, None), 1.1) * (1.0 - 0.45 * prof) * entree
    w = P[:, 2] * (1.4 + 1.8 * prof) + 0.05
    # la teinte vue à travers la peau est plus large que le vaisseau (diffusion) et s'efface
    # vite avec le calibre : les petites branches se voient surtout par leur relief
    v_int = np.clip(np.clip(rr, 0, None), 0, 1) * (1.0 - 0.5 * prof) * entree
    w_col = 1.5 * w
    # recherche dans le plan déroulé (a, φ·R) avec R ≤ rayon réel : on trouve un sur-ensemble
    R = max(float(np.min(rho_v)), 0.3)
    phi_v = F.ecart_angulaire(phi_v, 0.0)
    pts = np.column_stack([P[:, 0], P[:, 1] * R])
    # recopie des points proches de la couture (φ = ±π, ligne ventrale)
    pres = np.abs(P[:, 1]) > np.pi - 1.0
    if pres.any():
        dup = P[pres].copy()
        dup[:, 1] -= np.sign(dup[:, 1]) * 2 * np.pi
        P = np.concatenate([P, dup])
        pts = np.column_stack([P[:, 0], P[:, 1] * R])
        h, w, v_int, w_col = (np.concatenate([x, x[pres]]) for x in (h, w, v_int, w_col))
    arbre = cKDTree(np.column_stack([a_v, phi_v * R]))
    listes = arbre.query_ball_point(pts, r=w_col, return_sorted=False)
    longueurs = np.fromiter((len(x) for x in listes), dtype=np.int64, count=len(listes))
    if longueurs.sum() == 0:
        return depl, vis
    iv = np.fromiter(itertools.chain.from_iterable(listes), dtype=np.int64, count=int(longueurs.sum()))
    ip = np.repeat(np.arange(len(P)), longueurs)
    da = a_v[iv] - P[ip, 0]
    dphi = (phi_v[iv] - P[ip, 1]) * rho_v[iv]
    dist = np.sqrt(da * da + dphi * dphi)
    u = dist / w[ip]
    b = np.where(u < 1.0, (1.0 - u * u) ** 3, 0.0)
    np.maximum.at(depl, iv, h[ip] * b)
    uc = dist / w_col[ip]
    bc = np.where(uc < 1.0, (1.0 - uc * uc) ** 2, 0.0)
    np.maximum.at(vis, iv, v_int[ip] * bc)
    return depl, np.clip(vis, 0.0, 1.0)
