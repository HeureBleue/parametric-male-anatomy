"""Briques mathématiques du moteur géométrique.

Conventions
-----------
* Toutes les fonctions sont vectorisées (NumPy) et suivent les règles de diffusion
  (« broadcasting ») habituelles : on les applique à des grilles entières sans boucle.
* Angles en radians, longueurs en centimètres.
* Angle de section φ : mesuré autour de l'axe de la verge, φ = 0 du côté dorsal,
  φ = π du côté ventral (urètre).

Le choix des raccords est important pour la qualité de surface : on utilise une
transition C∞ (toutes les dérivées nulles aux extrémités), si bien que deux zones
raccordées par elle forment une surface sans discontinuité de courbure.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- transitions
def transition(x):
    """Transition C∞ monotone : 0 pour x ≤ 0, 1 pour x ≥ 1.

    ψ(x) = f(x) / (f(x) + f(1 − x)),  f(x) = exp(−1/x) si x > 0, 0 sinon.

    Toutes les dérivées de ψ s'annulent en 0 et en 1. Sa pente maximale vaut 2
    (en x = 1/2), contre 1,5 pour le « smoothstep » polynomial.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return transition(x[None])[0]
    out = (x >= 1.0).astype(float)
    milieu = (x > 0.0) & (x < 1.0)
    # on n'évalue les exponentielles que sur la zone de transition (souvent étroite)
    xm = x[milieu]
    # xm sous-normal : 1/xm déborde, exp(-inf) = 0, résultat exact
    with np.errstate(under="ignore", over="ignore"):
        fa = np.exp(-1.0 / xm)
        fb = np.exp(-1.0 / (1.0 - xm))
    out[milieu] = fa / (fa + fb)
    return out


def rampe(x, x0, x1):
    """0 avant x0, 1 après x1, transition C∞ entre les deux."""
    return transition((x - x0) / np.maximum(np.asarray(x1) - np.asarray(x0), 1e-9))


def creneau(x, x0, x1, douceur):
    """Fenêtre lisse valant 1 sur [x0, x1] et 0 au-delà de bords de largeur `douceur`."""
    return rampe(x, x0 - douceur, x0) * (1.0 - rampe(x, x1, x1 + douceur))


def gaussienne(x, sigma):
    """exp(−x² / 2σ²), évaluée seulement là où elle dépasse 1e-8 (|x| < 6σ)."""
    u = np.asarray(x / sigma, dtype=float)
    if u.ndim == 0 or u.size < 4096:
        return np.exp(-0.5 * u * u)
    out = np.zeros(u.shape)
    m = np.abs(u) < 6.0
    um = u[m]
    out[m] = np.exp(-0.5 * um * um)
    return out


# --------------------------------------------------------------------------- angulaire
def ecart_angulaire(phi, phi0):
    """Écart φ − φ0 ramené dans [−π, π[."""
    return np.mod(np.asarray(phi) - phi0 + np.pi, 2.0 * np.pi) - np.pi


def bosse_angulaire(dphi, demi_largeur):
    """Bosse angulaire périodique C∞ (de von Mises) : 1 en dphi = 0, ≈ 1/2 à ±demi_largeur.

    b(Δφ) = (exp(κ(cos Δφ − 1)) − exp(−2κ)) / (1 − exp(−2κ)),
    κ = ln 2 / (1 − cos(demi_largeur)).
    Elle vaut exactement 0 à l'opposé (Δφ = π) et reste lisse tout autour de la section.
    """
    w = np.clip(demi_largeur, 1e-3, np.pi - 1e-3)
    kappa = np.log(2.0) / (1.0 - np.cos(w))
    plancher = np.exp(-2.0 * kappa)
    return (np.exp(kappa * (np.cos(dphi) - 1.0)) - plancher) / (1.0 - plancher)


# --------------------------------------------------------------------------- formes
def quart_superellipse(x, n):
    """(1 − xⁿ)^(1/n) pour x ∈ [0, 1] : profil d'un quart de superellipse.

    n = 2 : quart de cercle ; n < 2 : plus pointu (ogive) ; n > 2 : plus carré.
    La pente est nulle en x = 0 et verticale en x = 1, ce qui ferme une surface
    de révolution sur son axe sans pointe.
    """
    x = np.clip(x, 0.0, 1.0)
    if np.ndim(x) == 0 or np.size(x) < 4096:
        return (1.0 - x ** n) ** (1.0 / n)
    # seule la zone 0 < x < 1 demande des puissances (coûteuses)
    out = (x <= 0.0).astype(float)
    m = (x > 0.0) & (x < 1.0)
    out[m] = (1.0 - x[m] ** n) ** (1.0 / n)
    return out


def arc_superellipse(nb, n):
    """Points (c, s) d'un quart de superellipse paramétré de (1, 0) à (0, 1).

    c = cos(θ)^(2/n), s = sin(θ)^(2/n). Pour n > 2 la courbure s'annule aux deux
    extrémités : raccord G2 avec des segments droits.
    """
    th = np.linspace(0.0, np.pi / 2.0, nb)
    return np.cos(th) ** (2.0 / n), np.sin(th) ** (2.0 / n)


def rayon_polaire_superellipse(phi, demi_largeur, demi_hauteur, n):
    """Rayon r(φ) de la superellipse |x/a|ⁿ + |y/b|ⁿ = 1, φ mesuré depuis +y.

    `demi_hauteur` et `n` peuvent dépendre de φ (tableaux) : c'est ainsi qu'on rend
    une section plus aplatie du côté dorsal que du côté ventral.
    """
    s = np.abs(np.sin(phi)) / demi_largeur
    c = np.abs(np.cos(phi)) / demi_hauteur
    with np.errstate(divide="ignore"):
        return (s ** n + c ** n) ** (-1.0 / n)


def perimetre_polaire(r, phi):
    """Périmètre du polygone fermé de sommets r_j (sin φ_j, cos φ_j).

    `r` a la forme (nφ, ...) : on calcule un périmètre par colonne.
    """
    ph = np.asarray(phi).reshape((-1,) + (1,) * (np.ndim(r) - 1))
    x, y = r * np.sin(ph), r * np.cos(ph)
    return np.hypot(np.roll(x, -1, axis=0) - x, np.roll(y, -1, axis=0) - y).sum(axis=0)


def aire_polaire(r, phi):
    """Aire du polygone fermé de sommets r_j (sin φ_j, cos φ_j), par colonne."""
    ph = np.asarray(phi).reshape((-1,) + (1,) * (np.ndim(r) - 1))
    x, y = r * np.sin(ph), r * np.cos(ph)
    return 0.5 * np.abs((x * np.roll(y, -1, axis=0) - np.roll(x, -1, axis=0) * y).sum(axis=0))


# --------------------------------------------------------------------------- min / max lissés
def lisse_max(a, b, k):
    """Maximum lissé C² (forme cubique d'I. Quilez) ; k = largeur de raccord.

    Identique à max(a, b) dès que |a − b| ≥ k ; au croisement il ajoute k/6.
    """
    k = np.maximum(k, 1e-9)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h ** 3 * k / 6.0


# --------------------------------------------------------------------------- bruit
def bruit3(P, graine, echelle):
    """Bruit de valeurs 3D lissé (interpolation quintique), dans [−1, 1]."""
    Q = P * echelle + graine * 17.31
    i = np.floor(Q).astype(np.int64)
    t = Q - i
    t = t * t * t * (t * (t * 6 - 15) + 10)
    out = np.zeros(len(P))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[:, 0] + dx) * 73856093) ^ ((i[:, 1] + dy) * 19349663) ^ ((i[:, 2] + dz) * 83492791)
                h = (h ^ (h >> 13)) * 1274126177
                val = ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1.0
                wx = t[:, 0] if dx else 1 - t[:, 0]
                wy = t[:, 1] if dy else 1 - t[:, 1]
                wz = t[:, 2] if dz else 1 - t[:, 2]
                out += val * wx * wy * wz
    return out
