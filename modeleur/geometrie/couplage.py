"""Couplage verge – scrotum : la verge repose sur le sac réellement simulé.

Les deux corps sont résolus chacun par son propre modèle physique (poutre sous pesanteur pour
la tige, membrane et testicules pour le sac) ; on alterne jusqu'à l'accord :

1. la poutre cherche son équilibre contre le sac de la passe précédente (au départ, une ellipse
   estimée d'après les réglages) ;
2. on construit la verge, puis le sac, qui se déforme sous elle (contact verge → sac) ;
3. on recommence avec la silhouette de ce sac, tant que l'axe bouge.

Le contact de la poutre est plan (sagittal, comme la poutre) : la silhouette est l'union des
coupes du sac dans la bande que la tige peut toucher (|x| < demi-largeur de la tige), avec sa
distance signée sur une grille.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

PAS = 0.08          # cm, grille de la silhouette
ECHELLE = 0.01      # m : la pénétration est comptée en centimètres (raideur du contact)


class Silhouette:
    """Distance signée (cm, positive dehors) à la silhouette sagittale d'une pièce."""

    def __init__(self, piece, demi_largeur):
        P = np.asarray(piece.points)
        bande = P[np.abs(P[:, 0]) < demi_largeur]
        if len(bande) < 10:
            bande = P
        y, z = bande[:, 1], bande[:, 2]
        self.y0, self.z0 = y.min() - 2.0, z.min() - 2.0
        ny = int(np.ceil((y.max() + 2.0 - self.y0) / PAS)) + 1
        nz = int(np.ceil((z.max() + 2.0 - self.z0) / PAS)) + 1
        plein = np.zeros((ny, nz), bool)
        plein[np.round((y - self.y0) / PAS).astype(int), np.round((z - self.z0) / PAS).astype(int)] = True
        plein = ndimage.binary_closing(plein, iterations=3)
        plein = ndimage.binary_fill_holes(plein)
        dehors = ndimage.distance_transform_edt(~plein) * PAS
        dedans = ndimage.distance_transform_edt(plein) * PAS
        self.d = dehors - dedans
        self.gy, self.gz = np.gradient(self.d, PAS)

    def distance(self, y_cm, z_cm):
        """(d, ∂d/∂y, ∂d/∂z) interpolés (cm)."""
        u = np.clip((y_cm - self.y0) / PAS, 0, self.d.shape[0] - 1.001)
        v = np.clip((z_cm - self.z0) / PAS, 0, self.d.shape[1] - 1.001)
        coords = np.vstack([u, v])
        f = lambda T: ndimage.map_coordinates(T, coords, order=1, mode="nearest")   # noqa: E731
        return f(self.d), f(self.gy), f(self.gz)

    def contact(self, y, z, rayons):
        """Pour la poutre (m) : pénétration (en cm, ≥ 0) de la tige de rayon `rayons` et ses
        dérivées par rapport à y et z (m)."""
        d, gy, gz = self.distance(100.0 * y, 100.0 * z)
        pen = np.maximum(rayons - d / 100.0, 0.0) / ECHELLE
        actif = pen > 0
        return pen, -gy * actif / ECHELLE, -gz * actif / ECHELLE


def ecart_axes(etat_a, etat_b):
    """Plus grand écart d'angle (rad) entre deux profils de tangage."""
    if etat_a is None or etat_b is None or etat_a.profil is None or etat_b.profil is None:
        return np.inf
    sa, ta = etat_a.profil
    sb, tb = etat_b.profil
    s = np.linspace(0.0, min(sa[-1], sb[-1]), 200)
    return float(np.max(np.abs(np.interp(s, sa, ta) - np.interp(s, sb, tb))))


def melanger(p_a, etat_a, p_b, etat_b, w):
    """Profil d'axe (1 − w)·a + w·b : paramètres et état de b, axe intermédiaire."""
    sa, ta = etat_a.profil
    sb, tb = etat_b.profil
    s = sa                                    # même grille que l'axe estimé (exact à w = 0)
    t = (1.0 - w) * ta + w * np.interp(s, sb, tb)
    p_b._tangage = (s, t)
    etat_b.profil = (s, t)
    return p_b, etat_b
