"""Maillages : topologie des grilles paramétriques, normales, contrôles de qualité.

Une pièce est un maillage polygonal mixte (quadrangles + triangles aux pôles).
Les quadrangles sont conservés tels quels pour l'export OBJ (plus agréables à
retravailler dans un logiciel de sculpture) et découpés en triangles pour le STL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy import sparse


@dataclass
class Piece:
    """Maillage d'une pièce anatomique et ses attributs par sommet."""
    nom: str
    points: np.ndarray                    # (n, 3) float64
    quads: np.ndarray                     # (q, 4) int64
    triangles: np.ndarray                 # (t, 3) int64
    normales: np.ndarray | None = None    # (n, 3)
    attributs: dict = field(default_factory=dict)   # tableaux (n,) : "region", "poids_gland", ...
    uv: np.ndarray | None = None          # (m, 2) coordonnées de texture (OBJ)
    quads_uv: np.ndarray | None = None    # (q, 4) indices dans uv
    triangles_uv: np.ndarray | None = None
    grille: tuple | None = None           # (nt, nphi) si la pièce vient d'une grille

    @property
    def nb_sommets(self):
        return len(self.points)

    @property
    def nb_faces(self):
        return len(self.quads) + len(self.triangles)

    def tous_triangles(self) -> np.ndarray:
        """Triangles de la pièce (quadrangles coupés selon leur plus courte diagonale)."""
        q = self.quads
        if len(q) == 0:
            return self.triangles
        P = self.points
        d02 = np.einsum("ij,ij->i", P[q[:, 2]] - P[q[:, 0]], P[q[:, 2]] - P[q[:, 0]])
        d13 = np.einsum("ij,ij->i", P[q[:, 3]] - P[q[:, 1]], P[q[:, 3]] - P[q[:, 1]])
        court = (d02 <= d13)[:, None]
        t1 = np.where(court, q[:, [0, 1, 2]], q[:, [0, 1, 3]])
        t2 = np.where(court, q[:, [0, 2, 3]], q[:, [1, 2, 3]])
        return np.concatenate([self.triangles, t1, t2])

    def faces_vtk(self) -> np.ndarray:
        """Tableau de connectivité au format VTK : [4, i, j, k, l, 3, i, j, k, ...]."""
        q = np.hstack([np.full((len(self.quads), 1), 4), self.quads])
        t = np.hstack([np.full((len(self.triangles), 1), 3), self.triangles])
        return np.concatenate([t.ravel(), q.ravel()]).astype(np.int64)

    def calculer_normales(self):
        self.normales = normales_sommets(self.points, self.quads, self.triangles)
        return self.normales


# --------------------------------------------------------------------------- topologie
@lru_cache(maxsize=16)
def topologie_grille(nt: int, nphi: int):
    """Topologie d'une grille (nt anneaux × nphi méridiens) fermée par deux pôles.

    Ligne 0 et ligne nt−1 sont réduites à un sommet unique chacune.
    Numérotation : pôle 0 → 0 ; anneau i (1 ≤ i ≤ nt−2), méridien j → 1 + (i−1)·nphi + j ;
    pôle final → dernier indice. Orientation : normales sortantes si le méridien est
    parcouru de la base vers la pointe avec la matière à sa gauche (voir verge.py).
    Renvoie (indice_grille → sommet, quads, triangles, uv, quads_uv, triangles_uv).
    """
    nb_anneaux = nt - 2
    idx = np.empty((nt, nphi), dtype=np.int64)
    idx[0] = 0
    idx[1:-1] = 1 + np.arange(nb_anneaux * nphi).reshape(nb_anneaux, nphi)
    idx[-1] = 1 + nb_anneaux * nphi

    j = np.arange(nphi)
    jn = (j + 1) % nphi
    # quadrangles entre anneaux i et i+1 (1 ≤ i ≤ nt−3)
    i = np.arange(1, nt - 2)[:, None]
    quads = np.stack([idx[i, j], idx[i, jn], idx[i + 1, jn], idx[i + 1, j]], axis=-1).reshape(-1, 4)
    # éventails aux pôles
    tri0 = np.stack([np.full(nphi, idx[0, 0]), idx[1, jn], idx[1, j]], axis=-1)
    tri1 = np.stack([idx[-2, j], idx[-2, jn], np.full(nphi, idx[-1, 0])], axis=-1)
    triangles = np.concatenate([tri0, tri1])

    # coordonnées de texture : grille (nt × (nphi+1)) avec couture en φ = 2π
    uvi = np.arange(nt * (nphi + 1)).reshape(nt, nphi + 1)
    uu, vv = np.meshgrid(np.arange(nphi + 1) / nphi, np.arange(nt) / (nt - 1))
    uv = np.stack([uu.ravel(), vv.ravel()], axis=-1)
    j1 = j + 1
    quads_uv = np.stack([uvi[i, j], uvi[i, j1], uvi[i + 1, j1], uvi[i + 1, j]], axis=-1).reshape(-1, 4)
    t0uv = np.stack([uvi[0, j], uvi[1, j1], uvi[1, j]], axis=-1)
    t1uv = np.stack([uvi[-2, j], uvi[-2, j1], uvi[-1, j]], axis=-1)
    triangles_uv = np.concatenate([t0uv, t1uv])
    for a in (idx, quads, triangles, uv, quads_uv, triangles_uv):
        a.setflags(write=False)
    return idx, quads, triangles, uv, quads_uv, triangles_uv


@lru_cache(maxsize=8)
def sphere_cubique(n: int):
    """Sphère unité obtenue en projetant un cube subdivisé (n × n par face).

    Projection équiangulaire (u ↦ tan(π/4 · u)) pour des quadrangles presque égaux ;
    pas de pôle, donc pas de triangles effilés. Renvoie (directions, quads).
    """
    t = np.tan(np.pi / 4.0 * np.linspace(-1.0, 1.0, n + 1))
    t[0], t[-1] = -1.0, 1.0          # tan(±π/4) exact, sinon les arêtes du cube ne se recollent pas
    U, V = np.meshgrid(t, t, indexing="ij")
    one = np.ones_like(U)
    faces = [
        np.stack([one, U, V], -1), np.stack([-one, V, U], -1),
        np.stack([V, one, U], -1), np.stack([U, -one, V], -1),
        np.stack([U, V, one], -1), np.stack([V, U, -one], -1),
    ]
    pts, quads_loc = [], []
    k = np.arange(n)
    a, b = np.meshgrid(k, k, indexing="ij")
    base = 0
    for F in faces:
        g = F.reshape(-1, 3)
        ij = lambda ii, jj: base + ii * (n + 1) + jj  # noqa: E731
        q = np.stack([ij(a, b), ij(a + 1, b), ij(a + 1, b + 1), ij(a, b + 1)], -1).reshape(-1, 4)
        # orientation sortante
        c = F[0, 0] + F[1, 0] + F[1, 1] + F[0, 1]
        nrm = np.cross(F[1, 0] - F[0, 0], F[0, 1] - F[0, 0])
        if np.dot(nrm, c) < 0:
            q = q[:, ::-1]
        pts.append(g)
        quads_loc.append(q)
        base += len(g)
    pts = np.concatenate(pts)
    quads = np.concatenate(quads_loc)
    uniq, inv = np.unique(pts, axis=0, return_inverse=True)
    quads = inv.ravel()[quads]
    d = uniq / np.linalg.norm(uniq, axis=1, keepdims=True)
    d.setflags(write=False)
    quads.setflags(write=False)
    return d, quads


# --------------------------------------------------------------------------- calculs
_INCIDENCES: dict = {}


def _incidence(faces, n):
    """Matrice creuse sommets × faces (1 si le sommet appartient à la face), mise en cache.

    Les topologies venant de caches (`topologie_grille`, `sphere_cubique`), la même
    matrice resservira à chaque reconstruction : l'accumulation des normales devient un
    simple produit matrice creuse × vecteurs.
    """
    cle = (id(faces), faces.shape, n)
    trouve = _INCIDENCES.get(cle)
    if trouve is not None and trouve[0] is faces:
        return trouve[1]
    k = faces.shape[1]
    M = sparse.csr_matrix((np.ones(faces.size), (faces.ravel(), np.repeat(np.arange(len(faces)), k))),
                          shape=(n, len(faces)))
    if len(_INCIDENCES) > 32:
        _INCIDENCES.clear()
    _INCIDENCES[cle] = (faces, M)
    return M


def _croix(u, v):
    """Produit vectoriel ligne à ligne (plus rapide que np.cross sur de grands tableaux)."""
    return np.stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1],
                     u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                     u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]], axis=-1)


def normales_sommets(points, quads, triangles):
    """Normales par sommet, moyennes des normales de faces pondérées par l'aire.

    Pour un quadrangle, (p2 − p0) × (p3 − p1) vaut deux fois son aire vectorielle,
    même s'il n'est pas plan.
    """
    n = len(points)
    P = points
    acc = np.zeros((n, 3))
    if len(quads):
        fn = _croix(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]])
        acc += _incidence(quads, n) @ fn
    if len(triangles):
        fn = _croix(P[triangles[:, 1]] - P[triangles[:, 0]], P[triangles[:, 2]] - P[triangles[:, 0]])
        acc += _incidence(triangles, n) @ fn
    nrm = np.sqrt(np.einsum("ij,ij->i", acc, acc))[:, None]
    return acc / np.maximum(nrm, 1e-30)


def volume_signe(points, triangles):
    """Volume (théorème de la divergence) ; positif si les normales sont sortantes."""
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    return float(np.einsum("ij,ij->i", a, _croix(b, c)).sum() / 6.0)


def aire(points, triangles):
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    v = _croix(b - a, c - a)
    return float(0.5 * np.sqrt(np.einsum("ij,ij->i", v, v)).sum())


def aire_volume(piece) -> tuple[float, float]:
    """Aire et volume d'une pièce fermée (quadrangles coupés selon une diagonale fixe)."""
    q = piece.quads
    tri = np.concatenate([piece.triangles, q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) if len(q) else piece.triangles
    return aire(piece.points, tri), volume_signe(piece.points, tri)


def aretes_non_manifold(triangles):
    """Nombre d'arêtes qui ne sont pas partagées par exactement deux triangles."""
    e = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    e = np.sort(e, axis=1)
    _, comptes = np.unique(e, axis=0, return_counts=True)
    return int((comptes != 2).sum())


def bilan_qualite(piece: Piece) -> dict:
    """Indicateurs de qualité utilisés par les tests et l'onglet « Mesures »."""
    tri = piece.tous_triangles()
    P = piece.points
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    aires = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    la = np.linalg.norm(b - a, axis=1)
    lb = np.linalg.norm(c - b, axis=1)
    lc = np.linalg.norm(a - c, axis=1)
    lmax = np.maximum(np.maximum(la, lb), lc)
    # rapport de forme normalisé : 1 pour un triangle équilatéral
    forme = np.where(lmax > 0, 4.0 * np.sqrt(3.0) * aires / np.maximum(la**2 + lb**2 + lc**2, 1e-30), 0.0)
    # angle dièdre entre faces voisines
    fn = np.cross(b - a, c - a)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    f = np.tile(np.arange(len(tri)), 3)
    cle = np.sort(e, axis=1)
    ordre = np.lexsort((cle[:, 1], cle[:, 0]))
    cle, f = cle[ordre], f[ordre]
    meme = np.all(cle[1:] == cle[:-1], axis=1)
    f1, f2 = f[:-1][meme], f[1:][meme]
    cosd = np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1.0, 1.0)
    diedres = np.degrees(np.arccos(cosd))
    return {
        "sommets": len(P),
        "triangles": len(tri),
        "aretes_non_manifold": aretes_non_manifold(tri),
        "volume": volume_signe(P, tri),
        "aire": float(aires.sum()),
        "aire_min": float(aires.min()),
        "forme_min": float(forme.min()),
        "forme_mediane": float(np.median(forme)),
        "diedre_max": float(diedres.max()),
        "diedre_p99": float(np.percentile(diedres, 99)),
        "fini": bool(np.isfinite(P).all()),
    }
