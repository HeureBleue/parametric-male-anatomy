"""Maillages des objets de comparaison (canette, bouteille, feuille A4 graduée…).

Repère local de chaque objet : grand axe selon +z, de 0 à sa longueur ; largeur selon y et
épaisseur selon x, centrées. La scène le place ensuite à côté du modèle (couché le long de la
verge ou debout sur le sol).
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from ..comparaison import OBJETS, Objet


def revolution(z, r, n=48) -> pv.PolyData:
    """Surface de révolution autour de z, fermée aux bouts (r(z) donné par points)."""
    z, r = np.asarray(z, float), np.asarray(r, float)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.stack([np.outer(r, np.cos(t)), np.outer(r, np.sin(t)), np.repeat(z[:, None], n, 1)], -1).reshape(-1, 3)
    m = len(z)
    faces = []
    for i in range(m - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces += [4, a, b, b + n, a + n]
    P = np.vstack([P, [[0, 0, z[0]], [0, 0, z[-1]]]])
    c0, c1 = len(P) - 2, len(P) - 1
    for j in range(n):
        faces += [3, c0, (j + 1) % n, j]
        faces += [3, c1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n]
    return pv.PolyData(P, faces=np.array(faces)).compute_normals(auto_orient_normals=True, split_vertices=False)


def _boite(ex, ly, lz) -> pv.PolyData:
    return pv.Box(bounds=(-ex / 2, ex / 2, -ly / 2, ly / 2, 0.0, lz)).triangulate()


def _canette(o: Objet):
    R, H = o.largeur / 2, o.longueur
    z = [0, 0.25, 0.6, H - 1.3, H - 0.55, H - 0.1, H]
    r = [R * 0.78, R * 0.97, R, R, R * 0.83, R * 0.82, R * 0.75]
    corps = revolution(z[:5], r[:5])
    haut = revolution(z[3:], r[3:])
    return [(corps, o.couleur, 1.0), (haut, "#c9ccd1", 1.0)]


def _bouteille(o: Objet):
    R, H = o.largeur / 2, o.longueur
    z = [0, 0.4, H * 0.62, H * 0.78, H * 0.86, H - 1.8]
    r = [R * 0.9, R, R, R * 0.62, R * 0.34, R * 0.32]
    corps = revolution(z, r)
    bouchon = revolution([H - 1.8, H - 0.05, H], [R * 0.4, R * 0.4, R * 0.36])
    return [(corps, o.couleur, o.opacite), (bouchon, "#2a6fd6", 1.0)]


def _feuille(o: Objet):
    """Feuille posée verticalement (plan yz) ; graduations au centimètre sur la face −x."""
    f = _boite(o.epaisseur, o.largeur, o.longueur)
    x = -o.epaisseur / 2 - 0.01
    lignes, pts = [], []
    def segment(p, q):
        pts.extend([p, q])
        lignes.extend([2, len(pts) - 2, len(pts) - 1])
    for k in range(int(o.longueur) + 1):          # grand côté, deux bords
        h = 1.0 if k % 5 == 0 else 0.6
        for s in (-1, 1):
            y = s * o.largeur / 2
            segment([x, y, k], [x, y - s * h, k])
    for k in range(int(o.largeur) + 1):           # petit côté, en bas
        h = 1.0 if k % 5 == 0 else 0.6
        y = -o.largeur / 2 + k
        segment([x, y, 0.0], [x, y, h])
    traits = pv.PolyData(np.array(pts, float), lines=np.array(lignes))
    return [(f, o.couleur, 1.0), (traits, "#303030", 1.0)]


def etiquettes_feuille(o: Objet):
    """Positions et textes des graduations tous les 5 cm (repère local)."""
    x = -o.epaisseur / 2 - 0.02
    pts, txt = [], []
    for k in range(5, int(o.longueur) + 1, 5):
        pts.append([x, o.largeur / 2 - 1.6, k])
        txt.append(str(k))
    return np.array(pts, float), txt


def _plaque(o: Objet):
    return [(_boite(o.epaisseur, o.largeur, o.longueur), o.couleur, 1.0)]


def _stylo(o: Objet):
    R = o.largeur / 2
    corps = revolution([0, 0.2, o.longueur - 3.2], [R * 0.5, R, R], n=6)
    pointe = revolution([o.longueur - 3.2, o.longueur - 0.6, o.longueur], [R * 0.9, R * 0.35, 0.05], n=24)
    bouchon = revolution([-0.01, 1.2], [R * 1.05, R * 1.05], n=24)
    return [(corps, o.couleur, 1.0), (pointe, "#c8c8c8", 1.0), (bouchon, "#1d4fb8", 1.0)]


def _banane(o: Objet):
    """Tube courbe : section circulaire le long d'un arc, effilé aux deux bouts."""
    n_s, n = 60, 24
    s = np.linspace(0, 1, n_s)
    angle = np.radians(55.0)
    rayon_arc = o.longueur / angle
    th = (s - 0.5) * angle
    # arc dans le plan yz, bombé vers +y ; z va de 0 à la corde
    C = np.stack([np.zeros_like(s), rayon_arc * (np.cos(th) - np.cos(angle / 2)),
                  rayon_arc * (np.sin(th) + np.sin(angle / 2))], -1)
    r = o.largeur / 2 * np.sin(np.pi * np.clip(s, 0.02, 0.98)) ** 0.45
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    X = np.array([1.0, 0.0, 0.0])
    N = np.cross(T, X)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = (C[:, None, :] + r[:, None, None] * (np.cos(t)[None, :, None] * X + np.sin(t)[None, :, None] * N[:, None, :]))
    P = P.reshape(-1, 3)
    faces = []
    for i in range(n_s - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces += [4, a, b, b + n, a + n]
    m = pv.PolyData(P, faces=np.array(faces)).compute_normals(auto_orient_normals=True)
    bout = revolution([C[-1, 2] - 0.05, C[-1, 2] + 0.8], [0.45, 0.4], n=12)
    bout.translate((0, C[-1, 1], 0), inplace=True)
    return [(m, o.couleur, 1.0), (bout, "#6b5a2a", 1.0)]


def _sphere(o: Objet):
    R = o.longueur / 2
    return [(pv.Sphere(radius=R, center=(0, 0, R), theta_resolution=48, phi_resolution=32), o.couleur, 1.0)]


def _oeuf(o: Objet):
    z = np.linspace(0, o.longueur, 40)
    u = z / o.longueur
    r = o.largeur / 2 * np.sqrt(np.clip(4 * u * (1 - u), 0, None)) * (1 + 0.12 * (0.5 - u))
    return [(revolution(z, r), o.couleur, 1.0)]


def _piece(o: Objet):
    """Disque dont la face regarde le côté (−x)."""
    d = revolution([0, o.epaisseur], [o.largeur / 2, o.largeur / 2], n=48)
    d.rotate_y(90, inplace=True)                 # axe du disque selon x
    d.translate((-o.epaisseur / 2, 0, o.largeur / 2), inplace=True)
    return [(d, o.couleur, 1.0)]


FORMES = {"canette": _canette, "bouteille": _bouteille, "feuille": _feuille, "plaque": _plaque,
          "stylo": _stylo, "banane": _banane, "sphere": _sphere, "oeuf": _oeuf, "piece": _piece}


def maillages(cle: str):
    """[(PolyData, couleur, opacité)] de l'objet, dans son repère local."""
    o = OBJETS[cle]
    return FORMES[o.forme](o)


def placement(cle: str, bornes, pose: str) -> np.ndarray:
    """Matrice 4×4 qui pose l'objet à côté du modèle.

    `bornes` = (xmin, xmax, ymin, ymax, zmin, zmax) du modèle. L'objet est à gauche du sujet
    (+x), derrière la verge en vue de profil droit et de trois-quarts.
    « le_long » : couché, grand axe selon +z à partir du plan pubien (z = 0), à hauteur de la
    racine (y = 0). « debout » : grand axe vertical, posé sur le sol (y = bas du modèle).
    """
    o = OBJETS[cle]
    xmin, xmax, ymin, ymax, zmin, zmax = bornes
    M = np.eye(4)
    if pose == "debout":
        # rotation autour de x : z local → y monde, y local → −z monde
        R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
        M[:3, :3] = R
        M[:3, 3] = (xmax + 1.5 + o.epaisseur / 2, ymin, max(zmax * 0.5, o.largeur / 2))
    else:
        M[:3, 3] = (xmax + 1.5 + o.epaisseur / 2, 0.0, 0.0)
    return M


def placement_le_long(cle: str, regle: dict, points: np.ndarray) -> np.ndarray:
    """Matrice 4×4 qui couche l'objet parallèlement à la verge.

    `regle` = règle dorsale du modèle (geometrie.verge._regle_dorsale) : origine J à la jonction
    pubis / verge, direction d vers la pointe (l'axe principal tel qu'on le mesure) et normale
    dorsale n. Le grand axe de l'objet suit d à partir du plan de J ; l'objet est à côté
    (côté +x), à hauteur du milieu de la verge, sans toucher aucun point du modèle.
    """
    o = OBJETS[cle]
    J = np.asarray(regle["origine"], float)
    d = np.asarray(regle["direction"], float)
    n = np.asarray(regle["normale"], float)
    n = n - (n @ d) * d
    n /= np.linalg.norm(n)
    e = np.cross(n, d)                         # repère direct (e, n, d) ; e ≈ +x pour une verge droite
    if e[0] < 0:                               # objet toujours du côté gauche du sujet (+x)
        e, n = -e, -n
    R = np.stack([e, n, d], axis=1)            # colonnes : x, y, z locaux dans le monde
    Q = np.asarray(points, float) - J
    s = Q @ d
    tige = Q[(s > 0.3) & (s < regle["longueur"])]
    tige = tige if len(tige) else Q
    hn = tige @ n
    milieu = 0.5 * (hn.min() + hn.max())
    # côté : au-delà de tout ce qui est devant le plan pubien (verge et scrotum)
    devant = Q[s > 0.3]
    cote = (devant if len(devant) else Q) @ e
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = J + e * (cote.max() + 1.5 + o.epaisseur / 2) + n * milieu
    return M
