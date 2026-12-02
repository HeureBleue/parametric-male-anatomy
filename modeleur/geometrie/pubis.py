"""Relief de la face avant du socle : mont du pubis, périnée, cuisses et plis de l'aine.

La face avant est un champ de hauteur dans le repère de la racine (x latéral, y vers le haut,
z vers l'avant, plan pubien z = 0) : z = −h(x, y), h ≥ 0 étant le recul de la peau. Une seule
fonction sert à la verge (`verge._prefixe`, qui en fait des méridiens), au scrotum et à la
peau unique (`scrotum.Paroi`, contacts) : les trois voient exactement la même paroi.

    h = H_m · (1 − ψ(w))                       mont du pubis : la paroi recule en s'éloignant
                                               de la racine (w = 1 au départ du congé, 0 au bord)
      + g(ρ) · E(ρ_s · u)                      relief du bas, mis en place hors du congé

* g(ρ) : 0 au départ du congé (ρ = r_in), 1 à 1,6 cm plus loin, C∞ : la paroi reste plane
  là où le congé G2 la rejoint ;
* ρ_s : rayon « saturé » (même valeur et pente nulle au bord du socle) : le recul arrive au
  bord avec une pente radiale nulle, et l'arrondi du bord le prolonge sans arête ;
* E = recul du périnée × s(t) × c(x) + pli de l'aine :
  - t : descente sous la racine, de 0 (racine) à 1 (bas du socle) ; s(t) = t² (2 − t)
    démarre à plat puis recule d'une pente régulière vers l'entrejambe ;
  - c(x) = exp(−(x / e_c)⁴) : seul l'espace entre les cuisses recule, les cuisses (|x| > e_c)
    restent en avant et encadrent le scrotum ;
  - pli de l'aine : sillon gaussien au bord de cet espace, du dessous de la racine vers le bas.
"""
from __future__ import annotations

import numpy as np

from . import fonctions as F

DEBUT_RELIEF = 1.6        # cm au-delà du congé avant que le relief du bas ne commence


def recul(x, y, r_in, R, H_m, relief):
    """Recul h ≥ 0 de la face avant du socle au point (x, y) (cm).

    r_in : rayon du départ du congé dans la direction de (x, y) ; R : rayon du bord avant de
    la face (contour du socle moins l'arrondi) ; H_m : bombement du mont du pubis ;
    relief = (recul du périnée, demi-écart des cuisses, profondeur du pli de l'aine,
    étendue du socle vers le bas).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    r_in, R = np.asarray(r_in, float), np.asarray(R, float)
    rho = np.hypot(x, y)
    L = np.maximum(R - r_in, 1e-6)
    w = np.clip((R - rho) / L, 0.0, 1.0)
    h = H_m * (1.0 - F.transition(w))
    perinee, ecart, pli, bas = relief
    if perinee <= 0 and pli <= 0:
        return h
    # rayon saturé : pente nulle au bord
    u = np.clip((rho - r_in) / L, 0.0, 1.0)
    rs = r_in + L * (1.0 - (1.0 - u) ** 2)
    k = rs / np.maximum(rho, 1e-9)
    xs, ys = x * k, y * k
    t = np.clip(-ys / max(bas, 1.0), 0.0, 1.0)
    s = t * t * (2.0 - t)
    canal = np.exp(-(xs / max(ecart, 0.5)) ** 4)
    sillon = pli * np.exp(-(((np.abs(xs) - ecart) / 0.9) ** 2)) * F.rampe(-ys, -0.5, 2.5)
    g = F.rampe(rho - r_in, 0.0, DEBUT_RELIEF)
    return h + g * (perinee * s * canal + sillon)


def recul_et_pente(x, y, r_in, R, H_m, relief, pas=1e-3):
    """(h, ∂h/∂x, ∂h/∂y) ; dérivées par différences centrées (r_in et R pris localement
    constants, comme pour la paroi)."""
    h = recul(x, y, r_in, R, H_m, relief)
    hx = (recul(x + pas, y, r_in, R, H_m, relief) - recul(x - pas, y, r_in, R, H_m, relief)) / (2 * pas)
    hy = (recul(x, y + pas, r_in, R, H_m, relief) - recul(x, y - pas, r_in, R, H_m, relief)) / (2 * pas)
    return h, hx, hy


def relief_socle(so) -> tuple:
    """Réglages du relief du bas, dans l'ordre attendu par `recul`."""
    return (float(so.recul_perinee), float(so.ecart_cuisses), float(so.pli_aine), float(so.hauteur_bas))
