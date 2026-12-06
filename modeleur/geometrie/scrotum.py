"""Scrotum : deux testicules dans un sac de peau, à l'équilibre sous la pesanteur.

Deux modèles, au choix (réglage « Physique du tissu ») :

1. Forme analytique (sans physique)
-----------------------------------
Surface étoilée : pour chaque direction ω d'une sphère cubique, on lance un rayon depuis
le centre et on calcule la distance r_i(ω) à laquelle il sort de chaque lobe ellipsoïdal
(|D⁻¹(r ω − c_i)|² = 1, racine positive). La surface est r(ω) = maxlisse(r_g, r_d ; k),
puis on applique l'étirement vers le bas (relâchement), le resserrement du col et le raphé.

2. Physique du tissu (statique)
-------------------------------
La peau est une membrane élastique fermée (maillage de quadrangles, sphère cubique) qui
contient deux testicules rigides (ellipsoïdes) suspendus à leurs cordons. On cherche la
position d'équilibre, c'est-à-dire le minimum de l'énergie totale :

    E = E_étirement + E_flexion + E_pesanteur + E_volume + E_contacts + E_cordons

* étirement : (K/2) Σ_arêtes w·s²·l₀², s = |e|/l₀ − 1 ; la peau résiste fortement à
  l'étirement (w = 1) et presque pas à la compression (w = 0,04) : comprimée, elle plisse au
  lieu de pousser (modèle de « champ de tension », comme un tissu) ;
* flexion : (K_f/2h²) Σ_sommets |Δx − Δx₀|², Δ = laplacien uniforme (rigidité de la chair) ;
  le raphé reçoit une courbure de repos rentrante, qui dessine le sillon médian ;
* pesanteur : Σ m g y, sur la peau (masse surfacique) et sur les testicules ;
* volume : (K_v/2) V_c ((V − V_c)/V_c)², tissu sous-cutané plus ou moins abondant ;
* contacts (pénalités) : la peau reste hors des testicules épaissis de la chair, hors de la
  paroi pubienne et hors de la verge ; chaque testicule reste dans sa moitié (septum) ;
* cordons : longueur maximale entre le pôle supérieur de chaque testicule et l'anneau
  inguinal (asymétrie : le gauche est souvent plus long).

Les testicules sont libres en translation : leur hauteur résulte de l'équilibre entre leur
poids, la tension des cordons et le soutien de la peau. La partie haute du sac, adossée au
pubis et à la base de la verge, est fixée.

Résolution : on résout sur un maillage grossier (sphère cubique n ≤ 16, ~1 500 sommets) par
L-BFGS (gradient analytique), puis on affine par subdivision de Catmull-Clark (surface limite
C² hors des 8 sommets de valence 3, C¹ en ces points). Les rides du dartos (plis
transversaux au raphé) sont ajoutées par déplacement normal, là où la simulation montre la
peau comprimée. Tout est déterministe : mêmes réglages, même forme.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import fonctions as F
from .cache import CacheLRU
from .maillage import Piece, _croix, sphere_cubique
from .verge import SCROTUM

# masse surfacique de la peau et masse d'un testicule (g/cm², g) ; g = 1 (unités relatives)
MASSE_PEAU = 0.25
MASSE_TESTICULE = 20.0
COMPRESSION = 0.04          # rigidité relative en compression (la peau plisse)
INCLINAISON_TESTICULE = np.radians(25.0)   # pôle supérieur vers l'avant


# =========================================================================== forme de repos
def _rayon_ellipsoide(d, centre, demi_axes):
    """Distance le long des directions d (n, 3), depuis l'origine, au bord d'un ellipsoïde
    contenant l'origine."""
    q = d / demi_axes
    m = -np.asarray(centre) / demi_axes
    A = np.einsum("ij,ij->i", q, q)
    Bq = 2.0 * (q @ m)
    Cq = float(m @ m) - 1.0          # < 0 : l'origine est à l'intérieur
    return (-Bq + np.sqrt(np.maximum(Bq**2 - 4 * A * Cq, 0.0))) / (2 * A)


def _geometrie_lobes(sc):
    W, Hh, Pz = sc.largeur, sc.hauteur, sc.profondeur
    ecart = sc.ecartement * W / 4.0
    ax = W / 2.0 - ecart
    ay, az = Hh / 2.0, Pz / 2.0
    ecart = min(ecart, 0.8 * ax)
    dy = float(np.clip(sc.asymetrie / 2.0, -0.5 * ay, 0.5 * ay))
    return ecart, ax, ay, az, dy


def _forme_analytique(sc, d, relachement=True, col=None):
    """Surface étoilée à deux lobes (coordonnées locales, centre du sac à l'origine)."""
    ecart, ax, ay, az, dy = _geometrie_lobes(sc)
    demi = np.array([ax, ay, az])
    r_g = _rayon_ellipsoide(d, (+ecart, -dy, 0.0), demi)    # lobe gauche (+x)
    r_d = _rayon_ellipsoide(d, (-ecart, +dy, 0.0), demi)    # lobe droit (−x)
    # sillon marqué en bas et derrière, effacé vers le haut où la peau forme un seul sac
    k = (1.0 - sc.sillon) * 1.2 * ax + 0.05 + 0.9 * F.rampe(d[:, 1], -0.3, 0.6)
    r = F.lisse_max(r_g, r_d, k)
    X = r[:, None] * d
    y = X[:, 1].copy()
    if relachement:
        X[:, 1] = np.where(y < 0, y * (1.0 + sc.relachement * F.rampe(-y / ay, 0.0, 1.0)), y)
    if col is None:
        fcol = 1.0 - sc.col * F.rampe(y / ay, 0.25, 1.2)
    else:   # sac de repos en poire : col étroit vers l'attache
        fcol = 1.0 - col * F.rampe(y / ay, -0.3, 1.0)
    X[:, 0] *= fcol
    X[:, 2] *= fcol
    return X


def _raphe(X, sc, ay):
    """Fin sillon sur la ligne médiane, sous et devant (déplacement radial rentrant)."""
    rad = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    raphe = 0.06 * sc.sillon * F.gaussienne(X[:, 0], 0.18) * (1.0 - F.rampe(X[:, 1] / ay, -0.2, 0.6))
    return X - rad * raphe[:, None]


def _centre(sc, infos_verge, ay, az):
    """Centre du sac : sous la racine, adossé à la paroi (qui recule vers le périnée)."""
    r_base = infos_verge.get("rayon_base_ventral", 1.8)
    y = -(r_base + 0.7 * ay + sc.abaissement)
    paroi = Paroi(infos_verge)
    z0 = float(paroi.z(np.array([0.0]), np.array([y]))[0]) if paroi.presente else 0.0
    return np.array([0.0, y, z0 + 0.55 * az + sc.avancee])


# =========================================================================== paroi pubienne
class Paroi:
    """Face avant du socle, z = z_p(x, y) (coordonnées du monde), et sa dérivée.

    Même champ de hauteur que verge._prefixe (pubis.recul) : mont du pubis, périnée qui
    recule sous la racine, cuisses, plis de l'aine.
    """

    def __init__(self, infos):
        s = infos.get("socle")
        self.presente = s is not None
        if self.presente:
            self.phi, self.r_in, self.R_w, self.e, self.H_m = s[:5]
            self.relief = tuple(s[5]) if len(s) > 5 else (0.0, 4.0, 0.0, 8.0)

    def bornes(self, x, y):
        """Rayons r_in et R − e de la paroi dans la direction de (x, y)."""
        phi = np.mod(np.arctan2(-x, y), 2 * np.pi)
        return (np.interp(phi, self.phi, self.r_in, period=2 * np.pi),
                np.interp(phi, self.phi, self.R_w, period=2 * np.pi) - self.e)

    def z(self, x, y, derivee=False, bornes=None):
        if not self.presente:
            z = np.full(np.shape(x), -1e3)
            return (z, np.zeros_like(z), np.zeros_like(z)) if derivee else z
        from .pubis import recul, recul_et_pente
        r_in, R = bornes if bornes is not None else self.bornes(x, y)
        if not derivee:
            return -recul(x, y, r_in, R, self.H_m, self.relief)
        h, hx, hy = recul_et_pente(x, y, r_in, R, self.H_m, self.relief)
        return -h, -hx, -hy


# =========================================================================== topologie
@lru_cache(maxsize=8)
def _topologie(n):
    """Opérateurs de la sphère cubique n : arêtes, laplacien uniforme, incidences."""
    d, quads = sphere_cubique(n)
    nv = len(d)
    q = np.asarray(quads)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    ne = len(e)
    D = sparse.csr_matrix((np.concatenate([np.ones(ne), -np.ones(ne)]),
                           (np.concatenate([e[:, 0], e[:, 1]]), np.tile(np.arange(ne), 2))), shape=(nv, ne))
    A = sparse.csr_matrix((np.ones(2 * ne), (np.concatenate([e[:, 0], e[:, 1]]),
                                            np.concatenate([e[:, 1], e[:, 0]]))), shape=(nv, nv))
    deg = np.asarray(A.sum(axis=1)).ravel()
    Lap = (sparse.diags(1.0 / deg) @ A - sparse.identity(nv)).tocsr()
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    nt = len(tri)
    Ti = [sparse.csr_matrix((np.ones(nt), (tri[:, k], np.arange(nt))), shape=(nv, nt)) for k in range(3)]
    return d, q, e, D, Lap, tri, Ti


@lru_cache(maxsize=8)
def _catmull_clark(n, niveaux):
    """Matrice de subdivision S (sommets fins × sommets grossiers) et quadrangles fins.

    Catmull-Clark sur maillage fermé de quadrangles : points de face (moyenne des 4
    sommets), points d'arête ((v_a + v_b + f₁ + f₂) / 4), points de sommet
    ((Q + 2R + (n − 3) P) / n). La composée de `niveaux` subdivisions est une seule matrice
    creuse : affiner une forme ou un attribut est un simple produit.
    """
    _, quads = sphere_cubique(n)
    q = np.asarray(quads)
    nv = int(q.max()) + 1
    S = sparse.identity(nv, format="csr")
    for _ in range(niveaux):
        nf = len(q)
        ar = np.stack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], axis=1)   # (nf, 4, 2)
        cles = np.sort(ar.reshape(-1, 2), axis=1)
        e, inv = np.unique(cles, axis=0, return_inverse=True)
        inv = inv.reshape(nf, 4)
        ne = len(e)
        # points de face
        Fm = sparse.csr_matrix((np.full(4 * nf, 0.25), (np.repeat(np.arange(nf), 4), q.ravel())), shape=(nf, nv))
        # faces adjacentes à chaque arête
        EF = sparse.csr_matrix((np.ones(4 * nf), (inv.ravel(), np.repeat(np.arange(nf), 4))), shape=(ne, nf))
        Emid = sparse.csr_matrix((np.full(2 * ne, 0.5), (np.repeat(np.arange(ne), 2), e.ravel())), shape=(ne, nv))
        Ep = 0.5 * Emid + 0.25 * (EF @ Fm)
        # points de sommet
        VF = sparse.csr_matrix((np.ones(4 * nf), (q.ravel(), np.repeat(np.arange(nf), 4))), shape=(nv, nf))
        VE = sparse.csr_matrix((np.ones(2 * ne), (e.ravel(), np.repeat(np.arange(ne), 2))), shape=(nv, ne))
        val = np.asarray(VE.sum(axis=1)).ravel()
        inv_n = sparse.diags(1.0 / val)
        Qm = sparse.diags(1.0 / np.asarray(VF.sum(axis=1)).ravel()) @ (VF @ Fm)
        Rm = inv_n @ (VE @ Emid)
        Vp = inv_n @ (Qm + 2.0 * Rm) + sparse.diags((val - 3.0) / val)
        Sk = sparse.vstack([Vp, Ep, Fm]).tocsr()
        # nouveaux quadrangles (orientation conservée)
        v = q
        ev = nv + inv
        fv = nv + ne + np.arange(nf)
        nq = np.concatenate([
            np.stack([v[:, 0], ev[:, 0], fv, ev[:, 3]], -1),
            np.stack([v[:, 1], ev[:, 1], fv, ev[:, 0]], -1),
            np.stack([v[:, 2], ev[:, 2], fv, ev[:, 1]], -1),
            np.stack([v[:, 3], ev[:, 3], fv, ev[:, 2]], -1)])
        S = (Sk @ S).tocsr()
        q = nq
        nv = nv + ne + nf
    S.sort_indices()
    q.setflags(write=False)
    return S, q


def niveaux_subdivision(resolution):
    """Résolution d'affichage → (n de simulation, niveaux de subdivision)."""
    k = 0
    while resolution / 2 ** k > 16:
        k += 1
    return max(6, int(round(resolution / 2 ** k))), k


# =========================================================================== simulation
def spheres_proches(sc, infos_verge, centre):
    """Sphères de la verge que la partie libre du sac peut toucher, y compris une fois
    descendue sous son poids (les autres n'influent pas sur l'équilibre : la verge peut
    alors changer sans refaire la simulation)."""
    ch = infos_verge.get("spheres")
    if ch is None:
        return np.zeros((0, 3)), np.zeros(0)
    P, r = ch
    d, _ = sphere_cubique(8)
    _, _, ay, az, _ = _geometrie_lobes(sc)
    X = _forme_analytique(sc, d, relachement=False, col=0.2 + 0.5 * sc.col)
    libre = X[:, 1] < 0.72 * ay
    X = X[libre] + centre
    descente = 0.6 * sc.hauteur * (0.3 + sc.relachement) + 0.8
    pts = np.concatenate([X, X - [0.0, descente, 0.0], X * [1.15, 1.0, 1.15] + centre * [-0.15, 0.0, -0.15]])
    dist, _ = cKDTree(pts).query(P)
    proche = dist < r + 0.9
    return P[proche], r[proche]


def _rotation_testicule():
    """Colonnes : axe latéral, grand axe (pôle supérieur), axe antéro-postérieur (monde)."""
    t = INCLINAISON_TESTICULE
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, np.cos(t), -np.sin(t)],
                     [0.0, np.sin(t), np.cos(t)]])


class Simulation:
    """Équilibre statique peau + testicules ; voir la docstring du module."""

    def __init__(self, p, infos_verge, n):
        sc = p.scrotum
        self.sc = sc
        d, q, e, D, Lap, tri, Ti = _topologie(n)
        self.q, self.e, self.D, self.Lap, self.tri, self.Ti = q, e, D, Lap, tri, Ti
        self.LapT = Lap.T.tocsr()
        self.Tall = sparse.hstack(Ti).tocsr()
        ecart, ax, ay, az, dy = _geometrie_lobes(sc)
        self.ay = ay
        X0 = _forme_analytique(sc, d, relachement=False, col=0.2 + 0.5 * sc.col)
        self.centre = _centre(sc, infos_verge, ay, az)
        X0 = X0 + self.centre
        self.X0 = X0
        nv = len(X0)

        # ------------------------------------------------ testicules (ellipsoïdes rigides)
        lg, dm = sc.testicule_longueur, sc.testicule_diametre
        self.R = _rotation_testicule()
        t = sc.epaisseur_tissu
        self.demi = np.array([0.42 * dm + t, 0.5 * lg + t, 0.5 * dm + t])
        cx = min(ecart + 0.15 * ax, ax)
        self.C0 = np.array([[+cx, -dy - 0.15 * ay, 0.0], [-cx, +dy - 0.15 * ay, 0.0]]) + self.centre
        # le testicule ne doit pas traverser le plan médian
        self.septum = 0.42 * dm + 0.08

        # ------------------------------------------------ cordons : anneaux inguinaux
        pole = self.R @ np.array([0.0, 0.5 * lg, 0.0])
        haut = self.centre[1] + ay + 1.2
        self.ancres = np.array([[+cx * 0.8, haut, -0.6], [-cx * 0.8, haut, -0.6]])
        self.pole = pole
        L0 = np.linalg.norm(self.C0 + pole - self.ancres, axis=1)
        allong = 1.0 + 0.35 * sc.relachement - 0.25 * sc.contraction
        self.L_cordon = np.maximum(L0 * allong + np.array([+0.5, -0.5]) * sc.asymetrie, 0.5)

        # ------------------------------------------------ peau
        tri_pts = X0[tri]
        aires_t = 0.5 * np.linalg.norm(_croix(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]), axis=1)
        self.A = (Ti[0] @ aires_t + Ti[1] @ aires_t + Ti[2] @ aires_t) / 3.0
        l0 = np.linalg.norm(X0[e[:, 0]] - X0[e[:, 1]], axis=1)
        self.l0 = l0 * (1.0 - 0.22 * sc.contraction)
        self.h = float(l0.mean())
        self.Delta0 = Lap @ X0
        # raphé : courbure de repos rentrante sur la ligne médiane (sous et devant)
        loc = X0 - self.centre
        n0 = loc / np.linalg.norm(loc, axis=1, keepdims=True)
        rap = F.gaussienne(loc[:, 0], 0.6 * self.h + 0.15) * (1.0 - F.rampe(loc[:, 1] / ay, 0.0, 0.7))
        self.Delta0 = self.Delta0 - (0.35 * sc.sillon * self.h * rap)[:, None] * n0
        self.raphe = rap

        # ------------------------------------------------ attaches (sommets fixés)
        self.paroi = Paroi(infos_verge)
        zp = self.paroi.z(X0[:, 0], X0[:, 1])
        fixe = (X0[:, 2] < zp + 0.15) | (loc[:, 1] > 0.72 * ay)
        if not self.paroi.presente:
            fixe |= loc[:, 2] < -0.45 * az
        self.fixe = fixe
        self.libres = np.nonzero(~fixe)[0]
        if self.paroi.presente:
            self.bornes_paroi = self.paroi.bornes(X0[:, 0], X0[:, 1])

        # ------------------------------------------------ verge (chaîne de sphères)
        self.spheres = None
        P, r = spheres_proches(sc, infos_verge, self.centre)
        if len(P):
            self.spheres = (P, r + 0.06, cKDTree(P))

        # ------------------------------------------------ constantes
        g = 0.35 + 1.65 * sc.relachement
        self.g = g
        self.K = 18.0 * (1.0 + 1.5 * sc.contraction)
        self.Kf = 0.09 * self.K * (1.0 + 4.0 * sc.epaisseur_tissu)
        self.Kc = 300.0
        # contact modéré : plus raide, le sac coincé sous une verge pendante bascule d'un côté ;
        # le reste du chevauchement devient un creux à la passe finale (ecarter_de_la_verge)
        self.Kv_verge = 0.4 * self.Kc
        self.Kcord = 400.0
        self.Kv = 40.0
        self.V_cible = None
        self.masse = MASSE_PEAU * self.A

    # ---------------------------------------------------------------- énergie
    def _volume(self, X):
        a, b, c = X[self.tri[:, 0]], X[self.tri[:, 1]], X[self.tri[:, 2]]
        return float(np.einsum("ij,ij->i", a, _croix(b, c)).sum() / 6.0), (a, b, c)

    def energie(self, v):
        if not np.isfinite(v).all():
            return np.inf, np.zeros_like(v)
        X = self.X0.copy()
        nl = len(self.libres)
        X[self.libres] = v[:3 * nl].reshape(-1, 3)
        C = v[3 * nl:].reshape(2, 3)
        G = np.zeros_like(X)
        GC = np.zeros((2, 3))
        E = 0.0
        e = self.e
        # étirement (tension seule, compression très souple)
        vec = X[e[:, 0]] - X[e[:, 1]]
        L = np.sqrt(np.einsum("ij,ij->i", vec, vec))
        s = L / self.l0 - 1.0
        w = np.where(s > 0, 1.0, COMPRESSION)
        E += 0.5 * self.K * float(np.sum(w * s * s * self.l0**2))
        f = (self.K * w * s * self.l0 / np.maximum(L, 1e-12))[:, None] * vec
        G += self.D @ f
        # flexion
        R = self.Lap @ X - self.Delta0
        E += 0.5 * self.Kf * float(np.sum(R * R))
        G += self.Kf * (self.LapT @ R)
        # pesanteur
        E += self.g * float(self.masse @ X[:, 1]) + self.g * MASSE_TESTICULE * float(C[:, 1].sum())
        G[:, 1] += self.g * self.masse
        GC[:, 1] += self.g * MASSE_TESTICULE
        # volume
        V, (a, b, c) = self._volume(X)
        if self.V_cible is None:
            self.V_cible = V * (0.78 + 0.3 * self.sc.plenitude)
        Vc = self.V_cible
        E += 0.5 * self.Kv * Vc * ((V - Vc) / Vc) ** 2
        dV = self.Kv * (V - Vc) / Vc / 6.0
        G += dV * (self.Tall @ np.concatenate([_croix(b, c), _croix(c, a), _croix(a, b)]))
        # contacts peau / testicules
        for j in range(2):
            Eq, gX, gC = self._contact_ellipsoide(X, C[j])
            E += Eq
            G += gX
            GC[j] += gC
        # paroi pubienne (peau et testicules)
        if self.paroi.presente:
            act = np.nonzero(X[:, 2] < 0.05)[0]        # la paroi est en z ≤ 0
            if len(act):
                bi = (self.bornes_paroi[0][act], self.bornes_paroi[1][act])
                zp, dzx, dzy = self.paroi.z(X[act, 0], X[act, 1], derivee=True, bornes=bi)
                pen = zp + 0.05 - X[act, 2]
                m = pen > 0
                act, pen, dzx, dzy = act[m], pen[m], dzx[m], dzy[m]
                k = self.Kc * self.A[act] * pen
                E += 0.5 * float(np.sum(k * pen))
                G[act, 2] -= k
                G[act, 0] += k * dzx
                G[act, 1] += k * dzy
            zc, dcx, dcy = self.paroi.z(C[:, 0], C[:, 1], derivee=True)
            pen = zc + self.demi[2] - C[:, 2]
            for j in np.nonzero(pen > 0)[0]:
                k = self.Kc * 4.0 * pen[j]
                E += 0.5 * k * pen[j]
                GC[j] += k * np.array([dcx[j], dcy[j], -1.0])
        # verge
        if self.spheres is not None:
            P, r, arbre = self.spheres
            _, k = arbre.query(X)
            k = np.minimum(k, len(P) - 1)          # point non fini : indice hors tableau
            dvec = X - P[k]
            dist = np.sqrt(np.einsum("ij,ij->i", dvec, dvec))
            pen = r[k] - dist
            act = pen > 0
            if act.any():
                kk = self.Kv_verge * self.A[act] * pen[act]
                E += 0.5 * float(np.sum(kk * pen[act]))
                G[act] -= (kk / np.maximum(dist[act], 1e-9))[:, None] * dvec[act]
        # septum : chaque testicule dans sa moitié
        for j, signe in ((0, 1.0), (1, -1.0)):
            pen = self.septum - signe * C[j, 0]
            if pen > 0:
                E += 0.5 * self.Kc * 4.0 * pen**2
                GC[j, 0] -= signe * self.Kc * 4.0 * pen
        # cordons
        U = C + self.pole
        vec = U - self.ancres
        L = np.linalg.norm(vec, axis=1)
        exc = L - self.L_cordon
        for j in np.nonzero(exc > 0)[0]:
            E += 0.5 * self.Kcord * exc[j] ** 2
            GC[j] += self.Kcord * exc[j] * vec[j] / L[j]
        grad = np.concatenate([G[self.libres].ravel(), GC.ravel()])
        return E, grad

    def _contact_ellipsoide(self, X, c):
        """Pénétration de la peau dans le testicule épaissi : profondeur radiale
        d = |q| (1/f − 1), f = |q / s| (norme de l'ellipsoïde), et son gradient."""
        q = (X - c) @ self.R
        s = self.demi
        qs = q / s
        f = np.sqrt(np.einsum("ij,ij->i", qs, qs))
        act = (f < 1.0) & (f > 1e-6)
        if not act.any():
            return 0.0, 0.0, np.zeros(3)
        qa, fa = q[act], f[act]
        nq = np.linalg.norm(qa, axis=1)
        d = nq * (1.0 / fa - 1.0)
        qh = qa / nq[:, None]
        grad_q = qh / fa[:, None] - nq[:, None] * (qa / s**2) / fa[:, None] ** 3 - qh
        k = self.Kc * self.A[act] * d
        E = 0.5 * float(np.sum(k * d))
        gX = np.zeros_like(X)
        gX[act] = (k[:, None] * grad_q) @ self.R.T
        return E, gX, -gX[act].sum(axis=0)

    # ---------------------------------------------------------------- résolution
    def _preconditionneur(self):
        """Approximation constante du hessien (rigidités d'étirement et de flexion, contacts
        probables), factorisée une fois : sert de métrique initiale au L-BFGS."""
        nv = len(self.X0)
        e = self.e
        w = 0.6 * self.K * np.ones(len(e))
        W = sparse.csr_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]),
                                                        np.concatenate([e[:, 1], e[:, 0]]))), shape=(nv, nv))
        Lg = sparse.diags(np.asarray(W.sum(axis=1)).ravel()) - W
        H = Lg + self.Kf * (self.Lap.T @ self.Lap)
        # contacts : la peau de la moitié basse s'appuie sur les testicules
        bas = np.clip(-(self.X0[:, 1] - self.centre[1]) / self.ay, 0.0, 1.0)
        H = H + sparse.diags(self.Kc * self.A * 0.15 * bas + 1e-6)
        lib = self.libres
        Hl = H.tocsr()[lib][:, lib].tocsc()
        from scipy.sparse.linalg import splu
        lu = splu(Hl, permc_spec="MMD_AT_PLUS_A")
        d_test = 0.25 * self.Kc * 8.0 + self.Kcord
        nl = len(lib)

        def resoudre(gv):
            out = np.empty_like(gv)
            out[:3 * nl] = lu.solve(gv[:3 * nl].reshape(-1, 3)).ravel()
            out[3 * nl:] = gv[3 * nl:] / d_test
            return out
        return resoudre

    def resoudre(self, iterations=80, tolerance=8e-4, depart=None):
        """L-BFGS préconditionné (récurrence à deux boucles, métrique initiale H₀ factorisée),
        recherche linéaire d'Armijo. Arrêt quand le pas devient inférieur à `tolerance` cm.
        `depart` = (X, C) d'un équilibre précédent de même topologie (aperçu)."""
        x = np.concatenate([self.X0[self.libres].ravel(), self.C0.ravel()])
        if (depart is not None and depart[0].shape == self.X0.shape
                and depart[1].shape == self.C0.shape
                and np.isfinite(depart[0]).all() and np.isfinite(depart[1]).all()):
            x = np.concatenate([depart[0][self.libres].ravel(), depart[1].ravel()])
        H0 = self._preconditionneur()
        f, g = self.energie(x)
        paires = []
        nit = nfev = 0
        for nit in range(1, iterations + 1):
            q = g.copy()
            alphas = []
            for s_, y_, rho in reversed(paires):
                a_ = rho * float(s_ @ q)
                q -= a_ * y_
                alphas.append(a_)
            r = H0(q)
            if paires:
                s_, y_, _ = paires[-1]
                r *= float(s_ @ y_) / max(float(y_ @ H0(y_)), 1e-30)
            for (s_, y_, rho), a_ in zip(paires, reversed(alphas)):
                b_ = rho * float(y_ @ r)
                r += s_ * (a_ - b_)
            d = -r
            pente = float(g @ d)
            if pente >= 0:                         # direction non descendante : on repart
                paires.clear()
                d = -H0(g)
                pente = float(g @ d)
            t = 1.0
            for _ in range(20):
                xn = x + t * d
                fn, gn = self.energie(xn)
                nfev += 1
                if fn <= f + 1e-4 * t * pente:
                    break
                t *= 0.5
            s_, y_ = xn - x, gn - g
            sy = float(s_ @ y_)
            if sy > 1e-12:
                paires.append((s_, y_, 1.0 / sy))
                if len(paires) > 12:
                    paires.pop(0)
            if not np.isfinite(fn):                # pas non fini : divergence
                x = xn
                break
            x, f, g = xn, fn, gn
            if np.abs(s_).max() < tolerance:
                break
        x0 = np.concatenate([self.X0[self.libres].ravel(), self.C0.ravel()])
        borne = 2.0 * float(np.ptp(self.X0, axis=0).max())
        if not (np.isfinite(x).all() and np.abs(x - x0).max() < borne):
            raise FloatingPointError("simulation du scrotum divergente")
        X = self.X0.copy()
        nl = len(self.libres)
        X[self.libres] = x[:3 * nl].reshape(-1, 3)
        self.iterations, self.evaluations = nit, nfev
        self.X = X
        self.C = x[3 * nl:].reshape(2, 3)
        # compression de la peau par sommet (moyenne sur les arêtes) : où naissent les rides
        vec = X[self.e[:, 0]] - X[self.e[:, 1]]
        s = np.linalg.norm(vec, axis=1) / self.l0 - 1.0
        comp = np.maximum(-s, 0.0)
        absD = abs(self.D)
        self.compression = (absD @ comp) / np.asarray(absD.sum(axis=1)).ravel()
        return X


# =========================================================================== rides
def _rides(X, N, centre, sc, poids, graine=3):
    """Plis du dartos : sillons transversaux au raphé, irréguliers (domaine déformé par un
    bruit), plus marqués près du raphé ; amplitude modulée par `poids` (0 → 1)."""
    if sc.rides <= 0:
        return np.zeros(len(X)), np.zeros(len(X))
    loc = X - centre
    theta = np.arctan2(loc[:, 2], -loc[:, 1])            # le long du raphé (0 = dessous)
    r = np.hypot(loc[:, 1], loc[:, 2])
    deform = 1.4 * F.bruit3(X, graine, 0.55) + 0.5 * F.bruit3(X, graine + 1, 1.3)
    lam = 0.55
    u = 2 * np.pi * (theta * r / lam) + deform * 2.2 + 0.8 * np.abs(loc[:, 0]) * F.bruit3(X, graine + 2, 0.8)
    profil = np.cos(u) + 0.35 * np.cos(2 * u + 0.9)
    plaques = 0.65 + 0.35 * F.bruit3(X, graine + 3, 0.9)
    lateral = 0.55 + 0.45 * np.exp(-0.5 * (loc[:, 0] / 2.2) ** 2)
    h = 0.085 * sc.rides * poids * plaques * lateral * profil
    return h, profil


# =========================================================================== construction
_CACHE = CacheLRU(60 * 2**20)
TOL_CHAUD = 2e-4    # tolérance du calcul complet parti de l'équilibre précédent
SEUIL_CHAUD = 0.3   # cm : écart de forme de repos (95e centile) au-delà duquel on part à froid


def _proche(X0_p, X0):
    """Le calcul complet ne part de l'équilibre précédent que si la forme de repos a peu
    changé (petit réglage) : partir d'un modèle très différent donnerait un équilibre qui
    dépend de l'historique."""
    if X0_p.shape != X0.shape:
        return False
    return float(np.percentile(np.linalg.norm(X0 - X0_p, axis=1), 95)) < SEUIL_CHAUD


def _infos_arrondies(infos):
    """Données de la verge utiles au scrotum, arrondies au dixième de millimètre : une
    retouche de la verge qui ne déplace sa base que de quelques microns ne relance pas la
    simulation, et le résultat reste exactement celui de ces données arrondies."""
    q = lambda x: np.round(np.asarray(x, dtype=float), 2)  # noqa: E731
    out = {"rayon_base_ventral": float(q(infos.get("rayon_base_ventral", 1.8)))}
    if infos.get("spheres") is not None:
        P, r = infos["spheres"]
        out["spheres"] = (q(P), q(r))
    so = infos.get("socle")
    if so is not None:
        # paroi : un seul rayon de départ (moyen, au millimètre) suffit sous la verge
        r_in = np.full(len(so[0]), round(float(np.mean(so[1])), 1))
        out["socle"] = (so[0], r_in, q(so[2]), float(so[3]), float(so[4])) + tuple(so[5:6])
    return out


def _cle(p, infos_verge):
    """Tout ce dont dépend l'équilibre : réglages du scrotum et de la résolution, base de la
    verge, paroi pubienne et partie de la verge proche du sac."""
    from dataclasses import astuple
    sc = p.scrotum
    _, _, ay, az, _ = _geometrie_lobes(sc)
    centre = _centre(sc, infos_verge, ay, az)
    P, r = spheres_proches(sc, infos_verge, centre)
    so = infos_verge.get("socle")
    paroi = None if so is None else (so[1].tobytes(), so[2].tobytes(), so[3], so[4], tuple(so[5]) if len(so) > 5 else ())
    return (astuple(sc), int(p.maillage.resolution_scrotum), infos_verge.get("rayon_base_ventral", 1.8),
            paroi, P.tobytes(), r.tobytes())


def construire_scrotum(p, infos_verge, apercu=False) -> Piece:
    """Pièce « scrotum ». En physique, le résultat est gardé en cache : tant que rien de ce
    dont dépend l'équilibre ne change, la simulation n'est pas refaite. En aperçu (curseur
    en mouvement), la résolution part de l'équilibre précédent avec moins d'itérations ; le
    calcul complet part à froid, ou de l'équilibre d'une passe précédente de la même
    construction (chaud.py) : il ne dépend que des réglages."""
    from . import chaud
    sc = p.scrotum
    res = int(p.maillage.resolution_scrotum)
    if not sc.physique:
        return _construire_analytique(p, infos_verge, res)
    infos_verge = _infos_arrondies(infos_verge)
    cle = _cle(p, infos_verge)
    n, niveaux = niveaux_subdivision(res)
    locale = ("scrotum", "complet", cle)
    if not apercu:
        trouve = chaud.lire(locale)
        if trouve is not None:
            return _copie(trouve)
    depart = _CACHE.get(("etat", n)) if apercu else chaud.lire(("scrotum", "etat", n))
    sim = None
    if depart is not None and not apercu:
        sim = Simulation(p, infos_verge, n)
        if not _proche(depart[2], sim.X0):
            depart = None              # forme trop différente : calcul complet à froid
    cle_c = ("complet", cle, chaud.empreinte(depart))
    trouve = None if apercu else _CACHE.get(cle_c)
    if trouve is None:
        # aperçu : peu d'itérations ; complet : même convergence qu'à froid, mais depuis un
        # équilibre voisin (quelques itérations)
        it, tol = (30, 2e-3) if apercu else (120, 2e-4)
        if depart is not None and not apercu:
            tol = TOL_CHAUD
        sim = sim or Simulation(p, infos_verge, n)
        try:
            Xs = sim.resoudre(iterations=it, tolerance=tol, depart=depart)
        except FloatingPointError:
            if depart is None:
                raise
            # équilibre précédent trop éloigné (réglages très différents) : simulation neuve à froid
            sim = Simulation(p, infos_verge, n)
            Xs = sim.resoudre(iterations=it if not apercu else 80, tolerance=tol)
        etat = (Xs, sim.C, sim.X0)
        _CACHE[("etat", n)] = etat     # départ de l'aperçu suivant
        piece = _affiner(sim, n, niveaux)
        if not apercu:
            _CACHE[cle_c] = (piece, etat)          # annuler / rétablir : même résultat, sans calcul
    else:
        piece, etat = trouve
    if not apercu:
        chaud.ranger(("scrotum", "etat", n), etat)
        chaud.ranger(locale, piece)
    return _copie(piece)


def _copie(piece):
    c = Piece(piece.nom, piece.points, piece.quads, piece.triangles, piece.normales, dict(piece.attributs))
    c.infos = getattr(piece, "infos", {})
    return c


def _affiner(sim, n, niveaux):
    """Subdivision de Catmull-Clark de l'équilibre, puis rides et raphé par déplacement."""
    sc = sim.sc
    S, quads = _catmull_clark(n, niveaux)
    X = S @ sim.X
    comp = S @ sim.compression
    fixe = np.clip(S @ sim.fixe.astype(float), 0.0, 1.0)
    piece = Piece("scrotum", X, np.asarray(quads), np.zeros((0, 3), dtype=np.int64))
    piece.calculer_normales()
    # rides : là où la peau est comprimée, et partout un peu si le dartos est contracté
    poids = np.clip(0.25 + 0.4 * sc.contraction + 6.0 * comp, 0.0, 1.0) * (1.0 - fixe) ** 2
    h, profil = _rides(X, piece.normales, sim.centre, sc, poids)
    loc = X - sim.centre
    raphe = 0.04 * sc.sillon * F.gaussienne(loc[:, 0], 0.14) * (1.0 - F.rampe(loc[:, 1] / sim.ay, -0.2, 0.6))
    piece.points = X + piece.normales * (h + raphe)[:, None]
    piece.calculer_normales()
    nb = len(X)
    piece.attributs = {"region": np.full(nb, SCROTUM, dtype=np.int8), "poids_gland": np.zeros(nb),
                       "pli": np.clip(-profil * poids * sc.rides, -1.0, 1.0)}
    d = S @ _topologie(n)[0]
    piece.infos = {"testicules": sim.C.copy(), "demi_axes": sim.demi, "rotation": sim.R,
                   "iterations": sim.iterations, "evaluations": sim.evaluations,
                   # pour la peau unique (peau_unique.py) : sac lisse, avant rides et raphé,
                   # et direction de chaque sommet sur la sphère de paramétrage
                   "lisse": X, "directions": d / np.linalg.norm(d, axis=1, keepdims=True),
                   "centre": sim.centre, "ay": sim.ay, "compression": comp}
    return piece


def _construire_analytique(p, infos_verge, n):
    sc = p.scrotum
    d, quads = sphere_cubique(n)
    _, _, ay, az, _ = _geometrie_lobes(sc)
    lisse = _forme_analytique(sc, d) + _centre(sc, infos_verge, ay, az)
    X = _raphe(lisse - _centre(sc, infos_verge, ay, az), sc, ay) + _centre(sc, infos_verge, ay, az)
    nb = len(X)
    piece = Piece("scrotum", X, np.asarray(quads), np.zeros((0, 3), dtype=np.int64),
                  attributs={"region": np.full(nb, SCROTUM, dtype=np.int8),
                             "poids_gland": np.zeros(nb)})
    piece.infos = {"lisse": lisse, "directions": np.asarray(d), "centre": _centre(sc, infos_verge, ay, az),
                   "ay": ay, "compression": np.zeros(nb)}
    piece.calculer_normales()
    return piece


def _voisinage(quads, n):
    """Matrice de moyenne des voisins (arêtes des quadrangles)."""
    q = np.asarray(quads)
    i = np.concatenate([q[:, k] for k in range(4)])
    j = np.concatenate([q[:, (k + 1) % 4] for k in range(4)])
    A = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(deg, 1.0)) @ A


def ecarter_de_la_verge(sac, verge, marge=0.10, debut=0.0, fondu=0.8, tours=6):
    """Les deux pièces ne se traversent pas : la peau du sac, souple, cède devant la verge.

    Chaque sommet du sac est comparé au point le plus proche de la surface de la verge :
    s'il passe sous cette surface (distance signée d = (X − P)·N < marge), il est repoussé le
    long de la normale de la verge. Le déplacement est étalé sur les voisins (la peau se creuse
    en cuvette au lieu de faire une marche), puis on recommence jusqu'à ne plus rien traverser.
    Près de la paroi pubienne (abscisse < debut + fondu) le sac reste attaché : l'effet s'y
    efface progressivement. Modifie `sac` en place et renvoie la pénétration maximale corrigée.
    """
    ax = verge.attributs.get("axial")
    if ax is None or not len(sac.points):
        return 0.0
    X = sac.points.copy()
    # seule la partie de la verge proche du sac compte
    lo, hi = X.min(axis=0) - marge, X.max(axis=0) + marge
    garde = (ax > debut) & np.all((verge.points > lo) & (verge.points < hi), axis=1)
    if not garde.any():
        return 0.0
    P, N, A = verge.points[garde], verge.normales[garde], ax[garde]
    arbre = cKDTree(P)
    # sommets du sac assez proches pour toucher ou pour être entraînés par l'étalement
    zone = np.nonzero(np.all((X > P.min(axis=0) - 2.5) & (X < P.max(axis=0) + 2.5), axis=1))[0]
    if not len(zone):
        return 0.0
    Z = X[zone]
    M = None
    pire = 0.0
    cand = np.arange(len(Z))
    for _ in range(tours):
        dist = np.full(len(Z), np.inf)
        k = np.zeros(len(Z), dtype=np.int64)
        dist[cand], k[cand] = arbre.query(Z[cand], distance_upper_bound=1.5)
        ok = np.isfinite(dist)
        cand = np.nonzero(dist < 0.8)[0]   # les tours suivants ne regardent que les sommets proches
        kk = np.where(ok, k, 0)
        d = np.einsum("ij,ij->i", Z - P[kk], N[kk])
        poids = F.rampe(A[kk], debut, debut + fondu)
        pen = np.where(ok & (d < marge), (marge - d) * poids, 0.0)
        if pen.max() <= 5e-3:          # au vingtième de millimètre près
            break
        pire = max(pire, float(pen.max()))
        if M is None:
            M = _voisinage(sac.quads, sac.nb_sommets)[zone][:, zone]
        D = pen[:, None] * N[kk]
        # étalement : le creux s'élargit doucement autour du contact (jamais moins que le contact)
        for _ in range(6):
            Dm = M @ D
            plus = np.einsum("ij,ij->i", Dm, Dm) > np.einsum("ij,ij->i", D, D)
            D = np.where(plus[:, None], 0.7 * Dm + 0.3 * D, D)
        Z = Z + D
    X[zone] = Z
    sac.points = X
    sac.calculer_normales()
    return pire
