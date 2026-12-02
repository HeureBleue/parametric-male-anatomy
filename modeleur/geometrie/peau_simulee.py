"""Peau simulée : membrane de particules et de contraintes (dynamique par positions).

La peau de la tige et le prépuce sont la grille (nt × nφ) du maillage de la verge. Chaque
sommet est une particule ; on cherche l'équilibre statique par projections successives de
contraintes (méthode PBD, Jacobi sur-relaxé, vectorisé) :

* **étirement** : chaque arête de la grille (le long de l'axe et autour) garde sa longueur de
  repos. La peau est raide en traction et presque sans raideur en compression (modèle de
  « champ de tension », comme pour le scrotum) : comprimée, elle plisse au lieu de pousser ;
* **flexion** : arêtes « à un sommet d'écart », souples, qui gardent la forme générale ;
* **adhérence** : rappel vers la position donnée par les paramètres, fort là où la peau repose
  sur le corps (tissu aréolaire lâche du dartos), faible là où elle ne repose sur rien (prépuce
  qui dépasse le gland) ;
* **pesanteur** : chute vers le bas (−y), proportionnelle au relâchement (1 − verrouillage) ;
* **contact** : la peau reste hors du corps sous-jacent (rayon du corps à son abscisse, plus
  l'épaisseur du prépuce là où il est double) et hors de la sphère apicale du gland ;
* **attaches** : la racine (paroi pubienne) et le gland découvert sont fixes.

Longueurs de repos : la peau garde sa surface d'érection. Quand la tige rétrécit (sections
× s_r, longueurs × s_a, voir erection.py), les arêtes de la peau sont donc trop longues de
1/s − 1 : autour de la tige partout, le long de la tige seulement pour ce que le prépuce
n'a pas absorbé en avançant sur le gland.

Plis : après l'équilibre, la compression restante ε d'une arête (1 − L/L₀) est rendue par des
plis de longueur d'onde λ dont la hauteur conserve la longueur de peau : pour un pli
sinusoïdal, L_arc/L ≈ 1 + (πA/λ)², d'où A = (λ/π)·√ε. Compression autour de la tige → plis
longitudinaux ; le long de la tige → anneaux. Les plis ne vont que vers l'extérieur (le corps
est dessous).

À 100 % (paroi verrouillée) rien ne bouge : le modèle est exactement celui des paramètres.
"""
from __future__ import annotations

import numpy as np

from . import fonctions as F
from .verge import PREPUCE, SILLON, TIGE

PAS_PESANTEUR = 0.012        # cm de chute par itération (pesanteur pleine, peau libre)
RAPPEL_APPUI = 0.25          # adhérence par itération là où la peau repose sur le corps
RAPPEL_LIBRE = 0.03          # … là où elle ne repose sur rien
K_TRACTION = 0.9
K_COMPRESSION = 0.02
K_FLEXION = 0.35
LAMBDA_AUTOUR = 0.45         # cm : plis longitudinaux (compression autour de la tige)
LAMBDA_LONG = 0.55           # cm : anneaux (compression le long de la tige)
ETIREMENT_ERECTION = 0.18    # la peau est tendue d'environ 18 % en érection (élastique)

_CACHE: dict = {}


# Arêtes de la grille, par famille : (décalage le long de l'axe, décalage autour, type)
# type 0 : autour (étirement), 1 : le long de l'axe (étirement), 2 : flexion (un sommet d'écart)
FAMILLES = ((0, 1, 0), (1, 0, 1), (2, 0, 2), (0, 2, 2))


def _vers(G, da, dc):
    """Valeur de G au sommet voisin (i + da, j + dc) ; la grille est périodique autour."""
    G = G[da:] if da else G
    return np.roll(G, -dc, axis=1) if dc else G


def _depuis(G, da, dc):
    """Report sur le sommet (i, j) d'une quantité portée par l'arête vers (i + da, j + dc),
    vue depuis l'autre extrémité."""
    if dc:
        G = np.roll(G, dc, axis=1)
    if da:
        G = np.concatenate([np.zeros((da,) + G.shape[1:]), G], axis=0)
    return G


def _origine(G, da):
    return G[:-da] if da else G


def simuler_peau(piece, infos, etat, p, apercu=False):
    """Déplace la peau de `piece` (en place) ; renvoie un résumé, ou None si rien à faire."""
    pe = infos.get("peau")
    if pe is None or etat is None:
        return None
    lache = float(np.clip(1.0 - etat.verrouillage, 0.0, 1.0))
    er = p.erection
    if lache < 1e-3:
        return None
    idx = pe["idx"]
    nt, nphi = idx.shape
    n = nt * nphi
    X0 = piece.points[idx].reshape(n, 3)
    reg, ax = pe["region"].ravel(), pe["axial"].ravel()
    corps, rayon = pe["corps"].ravel(), pe["rayon"].ravel()
    C = pe["centre"].reshape(n, 3)
    a_p = pe["a_p"]

    # ------------------------------------------------ particules mobiles et adhérence
    est_peau = np.isin(reg, (TIGE, SILLON, PREPUCE)).astype(float)
    w = est_peau * F.rampe(ax, a_p + 0.5, a_p + 1.5)
    # pesanteur : la peau de l'orifice (vers le pôle de la pointe) est portée par le tube du
    # prépuce, pas tirée seule vers le bas (sinon la pointe fait un bec)
    rang = np.arange(n) // nphi
    poids_g = w * (1.0 - F.rampe(rang, nt - 12, nt - 2))
    t_p = p.prepuce.epaisseur if p.prepuce.present else 0.0
    decolle = np.maximum(rayon - corps, 0.0)
    libre = F.rampe(decolle, t_p + 0.1, t_p + 0.6)            # ne repose pas sur le corps
    souple = max(er.souplesse_peau, 1e-3)
    rappel = (RAPPEL_APPUI * (1.0 - libre) + RAPPEL_LIBRE * libre) / souple
    r_min = corps + 0.8 * np.minimum(decolle, t_p) - 0.01
    # jamais plus loin que la position de départ (orifice, méat et veines y creusent déjà)
    r_min = np.minimum(r_min, np.linalg.norm(X0 - C, axis=1) - 0.005)

    # sphère apicale (au-delà de la pointe, il n'y a plus de corps sous la peau)
    ligne = pe["axial"][:, 0]
    i_a = int(np.argmin(np.abs(ligne - (pe["L"] - pe["R_a"]))))
    c_apex = pe["centre"][i_a, 0]
    r_apex = np.minimum(pe["R_a"] + 0.8 * t_p, np.linalg.norm(X0 - c_apex, axis=1) - 0.005)

    # ------------------------------------------------ longueurs de repos (grille nt × nφ)
    ech = etat.echelles or {}
    s_r = float(np.mean(ech.get("sections", [1.0])))
    s_a = float(np.mean(ech.get("longueurs", [1.0])))
    # la peau, élastique, se rétracte d'elle-même de son étirement d'érection : seul le surplus
    # au-delà plisse
    detente = 1.0 + ETIREMENT_ERECTION * (1.0 - etat.verrouillage)
    ex_c = max(1.0 / (s_r * detente) - 1.0, 0.0)
    ex_a = max(1.0 / (s_a * detente) - 1.0, 0.0) * (0.25 if p.prepuce.present else 1.0)
    grille = lambda v: v.reshape((nt, nphi) + v.shape[1:])     # noqa: E731
    X0g, Wg, Pg = grille(X0), grille(w), grille(est_peau)
    aretes = []
    deg = np.zeros((nt, nphi))
    for da, dc, typ in FAMILLES:
        d0 = _vers(X0g, da, dc) - _origine(X0g, da)
        L0 = np.linalg.norm(d0, axis=-1)
        if typ < 2:
            tissu = 0.5 * (_origine(Pg, da) + _vers(Pg, da, dc))
            L0 = L0 * (1.0 + tissu * (ex_c if typ == 0 else ex_a))
        wi, wj = _origine(Wg, da), _vers(Wg, da, dc)
        aretes.append((da, dc, typ, L0, wi, wj, 1.0 / np.maximum(wi + wj, 1e-9)))
        un = np.ones_like(L0)
        deg += _depuis(un, da, dc) if not da else np.concatenate([un, np.zeros((da, nphi))], axis=0)
        deg += _depuis(un, da, dc)
    relax = 3.2 / np.maximum(deg, 1.0)[..., None]

    # ------------------------------------------------ équilibre
    chute = grille(poids_g * PAS_PESANTEUR * lache * souple)[..., None] * np.array([0.0, -1.0, 0.0])
    rappel_g = grille(w * rappel)[..., None]
    Cg = grille(C)
    mob = Wg > 0
    rmin_g, rapex_g = grille(r_min), grille(r_apex)
    zone_apex = mob & grille(ax > pe["L"] - pe["R_a"])
    cle = (n, nphi)
    x = X0g.copy()
    iterations = 60
    if apercu and _CACHE.get("forme") == cle:
        x = X0g + _CACHE["deplacement"]
        iterations = 12
    for _ in range(iterations):
        x += chute
        x += rappel_g * (X0g - x)
        dx = np.zeros_like(x)
        for da, dc, typ, L0, wi, wj, inv in aretes:
            d = _vers(x, da, dc) - _origine(x, da)
            L = np.sqrt(np.einsum("...k,...k->...", d, d))
            c = L - L0
            if typ == 2:
                k = K_FLEXION
            else:                     # raide en traction seulement (champ de tension)
                k = np.where(c > 0, K_TRACTION, K_TRACTION * K_COMPRESSION)
            s_ = (k * c * inv / np.maximum(L, 1e-9))[..., None] * d
            if da:
                dx[:-da] += wi[..., None] * s_
            else:
                dx += wi[..., None] * s_
            dx -= _depuis(wj[..., None] * s_, da, dc)
        x += relax * dx
        # contact avec le corps (radial depuis l'axe) et avec la calotte du gland
        u = x - Cg
        r = np.sqrt(np.einsum("...k,...k->...", u, u))
        dedans = (r < rmin_g) & mob
        if dedans.any():
            x[dedans] = Cg[dedans] + u[dedans] * (rmin_g[dedans] / np.maximum(r[dedans], 1e-9))[:, None]
        v = x - c_apex
        rv = np.sqrt(np.einsum("...k,...k->...", v, v))
        dedans = (rv < rapex_g) & zone_apex
        if dedans.any():
            x[dedans] = c_apex + v[dedans] * (rapex_g[dedans] / np.maximum(rv[dedans], 1e-9))[:, None]
        x[-1] = x[-1].mean(axis=0)            # pôle de la pointe : un seul sommet
    _CACHE["forme"], _CACHE["deplacement"] = cle, x - X0g

    # ------------------------------------------------ plis (compression restante)
    eps_c = np.zeros((nt, nphi))
    eps_a = np.zeros((nt, nphi))
    nb_a = np.zeros((nt, nphi))
    for da, dc, typ, L0, wi, wj, inv in aretes[:2]:
        d = _vers(x, da, dc) - _origine(x, da)
        e = np.clip(1.0 - np.linalg.norm(d, axis=-1) / np.maximum(L0, 1e-9), 0.0, 0.6)
        if typ == 0:
            eps_c = 0.5 * (e + _depuis(e, 0, 1))
        else:
            eps_a[:-1] += e
            eps_a[1:] += e
            nb_a[:-1] += 1
            nb_a[1:] += 1
    eps_a /= np.maximum(nb_a, 1)
    eps_c, eps_a = eps_c.ravel(), eps_a.ravel()
    x = x.reshape(n, 3)
    phi = 2.0 * np.pi * (np.arange(n) % nphi) / nphi
    arc = phi * np.maximum(corps, 0.3)
    # crêtes irrégulières : bruit « ridé » étiré dans le sens du pli (une crête par longueur
    # d'onde en travers, longues et sinueuses dans le sens du pli)
    def cretes(u, v, graine):
        b = F.bruit3(np.column_stack([u, v, np.full(n, 0.37 * graine)]), graine, 1.0)
        return (1.0 - np.abs(b)) ** 4
    motif_c = cretes(0.35 * ax, arc / LAMBDA_AUTOUR, 21)     # plis longitudinaux
    motif_a = cretes(ax / LAMBDA_LONG, 0.35 * arc, 22)       # anneaux
    A_c = LAMBDA_AUTOUR / np.pi * np.sqrt(eps_c)
    A_a = LAMBDA_LONG / np.pi * np.sqrt(eps_a)
    # pas de plis sur le prépuce qui ne repose sur rien, ni là où les rangées se resserrent vers
    # l'orifice (crénelage ; l'orifice a déjà ses plis radiaux)
    h = er.plis_peau * w * (1.0 - libre) * (1.0 - F.rampe(rang, nt - 30, nt - 12)) * (A_c * motif_c + A_a * motif_a)
    radial = x - C
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    x = x + h[:, None] * radial
    x[(nt - 1) * nphi:] = x[(nt - 1) * nphi:].mean(axis=0)

    pts = piece.points.copy()
    pts[idx.ravel()] = x
    piece.points = pts
    piece.calculer_normales()
    return {"iterations": iterations, "deplacement_max": float(np.abs(x - X0).max()),
            "pli_max": float(h.max())}
