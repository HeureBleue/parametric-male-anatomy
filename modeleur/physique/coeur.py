"""Cœur physique unifié : recherche d'un équilibre statique par dynamique par positions (XPBD).

Un seul solveur pour tous les tissus. Unités CGS (cm, g, s ; forces en dynes).

Objets
------
* **particules** : sommets des peaux (membranes). Masse inerte (qui règle la convergence) et
  pesanteur séparées : l'équilibre ne dépend que des forces, la masse inerte est donc libre
  (`pesanteur_relative` = poids réel / masse inerte).
* **ressorts** : arêtes des membranes, flexion, fibres (dartos). Raideur en traction et raideur
  en compression distinctes : la peau résiste à l'étirement et plisse en compression.
* **corps** : ellipsoïdes rigides (testicules), libres en translation, suspendus à un cordon de
  longueur maximale ; le cordon est aussi un obstacle (capsule) pour la peau.
* **obstacle** : maillage triangulé fermé et fixe (verge, pubis, cuisses), distance signée.
* **contact de la peau avec elle-même** : sphères de rayon `rayon_peau` autour des particules
  (grille de hachage), hors voisins de la forme de repos.

Résolution
----------
Petits pas amortis ; une passe de contraintes par pas (Jacobi, corrections accumulées puis
divisées par un diviseur commun : action et réaction restent égales). On s'arrête quand la
vitesse maximale passe sous un seuil. Les noyaux sont compilés par NVIDIA Warp : carte
graphique CUDA si elle existe, processeur sinon (même code, mêmes résultats à l'arrondi près).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import suivi as _suivi

wp.config.quiet = True
_PRET = False


def appareil():
    """« cuda:0 » si disponible (et non désactivé par MODELEUR_PHYSIQUE=cpu), sinon « cpu »."""
    global _PRET
    if not _PRET:
        wp.init()
        _PRET = True
    if os.environ.get("MODELEUR_PHYSIQUE", "").lower() != "cpu" and wp.is_cuda_available():
        return "cuda:0"
    return "cpu"


# =========================================================================== noyaux
# Les sommes faites par plusieurs fils (ressorts, réactions, aires) passent par des entiers
# 64 bits en virgule fixe : l'addition entière ne dépend pas de l'ordre, le calcul est le même
# d'un lancement à l'autre (une somme de flottants par atomiques, non).
ECHELLE_FIXE = wp.constant(4294967296.0)
DEMARRAGE = 100        # premiers pas sans vitesse gardée (résolution des pénétrations de départ)
FORME = 0.01           # cm sur `controle` pas : en dessous, la forme est arrêtée (0 : critère coupé)
QUANTILE_FORME = 0.999 # part des points prise en compte (quelques points agités n'empêchent rien)
VOLUME_JUSTE = 0.02    # écart relatif au volume cible toléré pour s'arrêter sur la forme     # 2³² : pas de 2,3·10⁻¹⁰ cm


@wp.func
def _fixe(v: float) -> wp.int64:
    return wp.int64(wp.round(v * ECHELLE_FIXE))


@wp.func
def _ajouter(acc: wp.array2d(dtype=wp.int64), i: int, v: wp.vec3):
    wp.atomic_add(acc, i, 0, _fixe(v[0]))
    wp.atomic_add(acc, i, 1, _fixe(v[1]))
    wp.atomic_add(acc, i, 2, _fixe(v[2]))


@wp.func
def _prendre(acc: wp.array2d(dtype=wp.int64), i: int) -> wp.vec3:
    """Lit la somme et remet l'accumulateur à zéro."""
    v = wp.vec3(float(acc[i, 0]) / ECHELLE_FIXE, float(acc[i, 1]) / ECHELLE_FIXE,
                float(acc[i, 2]) / ECHELLE_FIXE)
    acc[i, 0] = wp.int64(0)
    acc[i, 1] = wp.int64(0)
    acc[i, 2] = wp.int64(0)
    return v


@wp.kernel
def _predire(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
             g_rel: wp.array(dtype=float), g: wp.vec3, amorti: float, dt: float,
             x_avant: wp.array(dtype=wp.vec3), delta: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x_avant[i] = x[i]
    delta[i] = wp.vec3(0.0, 0.0, 0.0)
    if w[i] > 0.0:
        vi = (v[i] + g * (g_rel[i] * dt)) * amorti
        v[i] = vi
        x[i] = x[i] + vi * dt


@wp.kernel
def _ressorts(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
              a: wp.array(dtype=int), b: wp.array(dtype=int), l0: wp.array(dtype=float),
              k_t: wp.array(dtype=float), k_c: wp.array(dtype=float), dt: float,
              delta: wp.array2d(dtype=wp.int64)):
    e = wp.tid()
    i = a[e]
    j = b[e]
    wi = w[i]
    wj = w[j]
    ws = wi + wj
    if ws == 0.0:
        return
    d = x[i] - x[j]
    L = wp.length(d)
    if L < 1.0e-9:
        return
    C = L - l0[e]
    k = k_t[e]
    if C < 0.0:
        k = k_c[e]
    if k <= 0.0:
        return
    dl = -C / (ws + 1.0 / (k * dt * dt))
    n = d / L
    _ajouter(delta, i, n * (wi * dl))
    _ajouter(delta, j, n * (-wj * dl))


@wp.kernel
def _ressorts_raides(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                     a: wp.array(dtype=int), b: wp.array(dtype=int), l0: wp.array(dtype=float),
                     compression: wp.array(dtype=float), debut: int):
    """Gauss-Seidel sur une couleur (aucun sommet partagé) : traction rigide, compression molle."""
    e = debut + wp.tid()
    i = a[e]
    j = b[e]
    wi = w[i]
    wj = w[j]
    ws = wi + wj
    if ws == 0.0:
        return
    d = x[i] - x[j]
    L = wp.length(d)
    if L < 1.0e-9:
        return
    C = L - l0[e]
    if C < 0.0:
        C = C * compression[e]
    n = d * (C / (L * ws))
    x[i] = x[i] - n * wi
    x[j] = x[j] + n * wj


@wp.kernel
def _appliquer(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
               delta: wp.array(dtype=wp.vec3), inv_diviseur: float, pas_max: float):
    i = wp.tid()
    if w[i] > 0.0:
        d = delta[i] * inv_diviseur
        n = wp.length(d)
        if n > pas_max:
            d = d * (pas_max / n)
        x[i] = x[i] + d
    delta[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _appliquer_fixe(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                    delta: wp.array2d(dtype=wp.int64), inv_diviseur: float, pas_max: float):
    i = wp.tid()
    d = _prendre(delta, i) * inv_diviseur
    if w[i] > 0.0:
        n = wp.length(d)
        if n > pas_max:
            d = d * (pas_max / n)
        x[i] = x[i] + d


@wp.kernel
def _contact_corps(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                   c: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
                   demi: wp.array(dtype=wp.vec3), inv_masse_corps: wp.array(dtype=float),
                   ancre: wp.array(dtype=wp.vec3), pole: wp.array(dtype=wp.vec3),
                   rayon_cordon: float, marge: float, cordon_actif: wp.array(dtype=float),
                   delta_corps: wp.array2d(dtype=wp.int64)):
    """Peau hors des ellipsoïdes (épaissis de `marge`) et hors des cordons ; réaction sur le corps."""
    i = wp.tid()
    wi = w[i]
    if wi == 0.0:
        return
    p = x[i]
    for k in range(c.shape[0]):
        R = rot[k]
        s = demi[k] + wp.vec3(marge, marge, marge)
        q = wp.transpose(R) * (p - c[k])
        f = wp.length(wp.cw_div(q, s))
        if f < 1.0 and f > 1.0e-6:
            # sortie le long de la normale de l'ellipsoïde (gradient), longueur au premier ordre
            grad = wp.cw_div(q, wp.cw_mul(s, s)) / f
            gn = wp.length(grad)
            d = R * (grad * ((1.0 - f) / (gn * gn)))
            wb = inv_masse_corps[k]
            part = wi / (wi + wb)
            p = p + d * part
            _ajouter(delta_corps, k, d * (part - 1.0))
        # cordon : capsule entre l'anneau inguinal et le pôle supérieur
        if rayon_cordon > 0.0 and cordon_actif[i] > 0.0:
            a0 = ancre[k]
            b0 = c[k] + pole[k]
            ab = b0 - a0
            t = wp.clamp(wp.dot(p - a0, ab) / wp.max(wp.dot(ab, ab), 1.0e-9), 0.0, 1.0)
            h = p - (a0 + ab * t)
            dist = wp.length(h)
            r = rayon_cordon * (0.55 + 0.45 * t) * cordon_actif[i]
            if dist < r and dist > 1.0e-6:
                p = p + h * ((r - dist) / dist)
    x[i] = p


@wp.kernel
def _contact_obstacle(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                      x_avant: wp.array(dtype=wp.vec3), marge: wp.array(dtype=float),
                      maillage: wp.uint64, portee: float, frottement: wp.array(dtype=float)):
    i = wp.tid()
    if w[i] == 0.0 or marge[i] <= 0.0:
        return
    p = x[i]
    q = wp.mesh_query_point_sign_normal(maillage, p, portee)
    if not q.result:
        return
    pc = wp.mesh_eval_position(maillage, q.face, q.u, q.v)
    d = p - pc
    L = wp.length(d)
    dist = L * q.sign
    if dist >= marge[i]:
        return
    n = wp.mesh_eval_face_normal(maillage, q.face)
    if L > 1.0e-5:
        n = d * (q.sign / L)
    p = p + n * wp.min(marge[i] - dist, 0.05)          # sortie progressive (pas d'éjection)
    # au contact, le mouvement du pas est freiné (frottement et amortissement) : dans un coin
    # rentrant, le point le plus proche change de face d'un pas à l'autre
    g = p - x_avant[i]
    gn = wp.dot(g, n)
    x[i] = x_avant[i] + n * wp.max(gn, 0.0) + (g - n * gn) * (1.0 - frottement[i])


@wp.kernel
def _contact_soi(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                 repos: wp.array(dtype=wp.vec3), grille: wp.uint64, rayon: wp.array(dtype=float),
                 r_max: float, ecart: wp.array(dtype=float), groupe: wp.array(dtype=int),
                 fixes: wp.array(dtype=int), delta: wp.array(dtype=wp.vec3)):
    """Sphères de rayon propre à chaque particule. Dans un même groupe (une même nappe), les
    voisines au repos (plus proches que `ecart`) sont ignorées ; entre groupes, tout compte.
    `fixes` (par groupe) : 0, les particules fixes de ce groupe ne repoussent pas."""
    i = wp.tid()
    wi = w[i]
    if wi == 0.0 or rayon[i] <= 0.0:
        return
    p = x[i]
    acc = wp.vec3(0.0, 0.0, 0.0)
    for j in wp.hash_grid_query(grille, p, rayon[i] + r_max):
        if j == i or rayon[j] <= 0.0:
            continue
        if w[j] == 0.0 and fixes[groupe[j]] == 0:
            continue
        if groupe[i] == groupe[j] and wp.length(repos[i] - repos[j]) < wp.max(ecart[i], ecart[j]):
            continue
        d_min = rayon[i] + rayon[j]
        d = p - x[j]
        L = wp.length(d)
        if L < d_min and L > 1.0e-6:
            acc = acc + d * ((d_min - L) / L * wi / (wi + w[j]))
    delta[i] = acc * 0.5


@wp.func
def _abscisse(p: wp.vec3, a0: float, C: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.vec3),
              s0: float, ds: float):
    """Abscisse du pied de la perpendiculaire à l'axe (stations régulières), départ `a0`."""
    a = a0
    nk = C.shape[0]
    for _ in range(4):
        u = wp.clamp((a - s0) / ds, 0.0, float(nk) - 1.001)
        k = int(u)
        f = u - float(k)
        c = C[k] * (1.0 - f) + C[k + 1] * f
        t = wp.normalize(T[k] * (1.0 - f) + T[k + 1] * f)
        a = a + wp.dot(p - c, t)
    return a


@wp.func
def _centre(a: float, C: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.vec3), s0: float, ds: float):
    nk = C.shape[0]
    u = wp.clamp((a - s0) / ds, 0.0, float(nk) - 1.001)
    k = int(u)
    f = u - float(k)
    t = wp.normalize(T[k] * (1.0 - f) + T[k + 1] * f)
    return C[k] * (1.0 - f) + C[k + 1] * f + t * (a - wp.clamp(a, s0, s0 + ds * float(nk - 1)))


FEUILLETS_PAS = wp.constant(0.01)    # cm : poussée au plus, par pas, du feuillet externe
FEUILLETS_MAX = wp.constant(0.5)     # cm


@wp.kernel
def _feuillets(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), abs_: wp.array(dtype=float),
               C: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.vec3), s0: float, ds: float,
               nt: int, nphi: int, ecart: float, exclus: int, part: float):
    """Deux feuillets d'un manchon (grille nt × nφ, rangées le long de l'axe), colonne par
    colonne : le pli est la rangée la plus avancée ; avant lui le feuillet externe, après lui
    l'interne, dessous. L'externe reste au moins à `ecart` (radialement) au-dessus de l'interne."""
    j = wp.tid()
    f = int(0)
    amax = float(-1.0e30)
    for i in range(nt):
        q = i * nphi + j
        a = _abscisse(x[q], abs_[q], C, T, s0, ds)
        abs_[q] = a
        if a > amax:
            amax = a
            f = i
    debut_int = f + exclus
    fin_ext = f - exclus
    if debut_int >= nt - 1 or fin_ext <= 0:
        return
    # pour chaque particule externe, tous les segments du feuillet interne qui couvrent son
    # abscisse (le feuillet froncé n'est pas monotone) : elle reste au-dessus du plus haut
    for i in range(fin_ext):
        p = i * nphi + j
        if w[p] == 0.0:
            continue
        a = abs_[p]
        h = float(-1.0)
        for q in range(debut_int, nt - 1):
            p0 = q * nphi + j
            p1 = (q + 1) * nphi + j
            a0 = abs_[p0]
            a1 = abs_[p1]
            lo = wp.min(a0, a1)
            hi = wp.max(a0, a1)
            if a < lo or a > hi:
                continue
            u = (a - a0) / wp.max(a1 - a0, 1.0e-9)
            if hi - lo < 1.0e-9:
                u = 0.5
            r0 = wp.length(x[p0] - _centre(a0, C, T, s0, ds))
            r1 = wp.length(x[p1] - _centre(a1, C, T, s0, ds))
            h = wp.max(h, (1.0 - u) * r0 + u * r1 + ecart)
        if h < 0.0:
            continue
        c = _centre(a, C, T, s0, ds)
        d = x[p] - c
        r = wp.length(d)
        # au plus FEUILLETS_PAS par pas ; au-delà de FEUILLETS_MAX d'écart, les feuillets sont
        # trop mêlés pour être démêlés ici (le contact de la peau avec elle-même s'en charge)
        if r < h and r > 1.0e-9 and h - r < FEUILLETS_MAX:
            x[p] = c + d * ((r + wp.min(part * (h - r), FEUILLETS_PAS)) / r)


@wp.kernel
def _vitesses(x: wp.array(dtype=wp.vec3), x_avant: wp.array(dtype=wp.vec3),
              v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), inv_dt: float,
              vmax: wp.array(dtype=float)):
    i = wp.tid()
    if w[i] > 0.0:
        vi = (x[i] - x_avant[i]) * inv_dt
        v[i] = vi
        wp.atomic_max(vmax, 0, wp.length(vi))


@wp.kernel
def _corps_obstacle(c: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
                    demi: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                    maillage: wp.uint64, portee: float, marge: float,
                    delta_obst: wp.array2d(dtype=wp.int64), compte_obst: wp.array(dtype=float)):
    """Points répartis sur chaque ellipsoïde : ceux qui entrent dans l'obstacle le repoussent."""
    k, m = wp.tid()
    p = c[k] + rot[k] * wp.cw_mul(demi[k], directions[m])
    q = wp.mesh_query_point_sign_normal(maillage, p, portee)
    if not q.result:
        return
    pc = wp.mesh_eval_position(maillage, q.face, q.u, q.v)
    h = p - pc
    L = wp.length(h)
    dist = L * q.sign
    if dist < marge and L > 1.0e-6:
        _ajouter(delta_obst, k, h * (q.sign / L) * (marge - dist))
        wp.atomic_add(compte_obst, k, 1.0)


@wp.kernel
def _corps(c: wp.array(dtype=wp.vec3), vc: wp.array(dtype=wp.vec3),
           delta_corps: wp.array2d(dtype=wp.int64), ancre: wp.array(dtype=wp.vec3),
           pole: wp.array(dtype=wp.vec3), l_cordon: wp.array(dtype=float),
           cote: wp.array(dtype=float), septum: float, rayon: wp.array(dtype=float),
           g: wp.vec3, amorti: float, dt: float, delta_obst: wp.array2d(dtype=wp.int64),
           compte_obst: wp.array(dtype=float), vmax: wp.array(dtype=float)):
    k = wp.tid()
    v = (vc[k] + g * dt) * amorti
    p0 = c[k]
    p = p0 + v * dt + _prendre(delta_corps, k)
    # cordon : longueur maximale entre l'anneau et le pôle supérieur
    d = p + pole[k] - ancre[k]
    L = wp.length(d)
    if L > l_cordon[k]:
        p = p - d * (1.0 - l_cordon[k] / L)
    # cloison médiane : chaque testicule reste dans sa moitié
    e = septum - cote[k] * p[0]
    if e > 0.0:
        p = p + wp.vec3(cote[k] * e, 0.0, 0.0)
    # obstacle (pubis, verge, cuisses) : moyenne des pénétrations des points de sa surface
    d_obst = _prendre(delta_obst, k)
    if compte_obst[k] > 0.0:
        p = p + d_obst * (0.6 / compte_obst[k])
    compte_obst[k] = 0.0
    c[k] = p
    vc[k] = (p - p0) / dt
    wp.atomic_max(vmax, 0, wp.length(vc[k]))


@wp.kernel
def _aires(x: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.vec3i), origine: wp.vec3,
           nA: wp.array2d(dtype=wp.int64), volume: wp.array(dtype=wp.int64)):
    """Vecteur aire de chaque sommet (somme des tiers d'aire orientée de ses triangles) et volume."""
    t = wp.tid()
    i = tri[t][0]
    j = tri[t][1]
    k = tri[t][2]
    c = wp.cross(x[j] - x[i], x[k] - x[i]) / 6.0
    _ajouter(nA, i, c)
    _ajouter(nA, j, c)
    _ajouter(nA, k, c)
    wp.atomic_add(volume, 0, _fixe(wp.dot(x[i] - origine, wp.cross(x[j] - origine, x[k] - origine)) / 6.0))


@wp.kernel
def _pression(x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), nA: wp.array2d(dtype=wp.int64),
              poids: wp.array(dtype=float), p0: float, gamma: float, bas: wp.vec3, origine: wp.vec3,
              dt: float, pas_max: float):
    """Contenu du sac : pression p0 + γ·profondeur (plus lourd en bas), le long de la normale."""
    i = wp.tid()
    aire = _prendre(nA, i)
    if w[i] > 0.0:
        p = wp.max(p0 + gamma * wp.dot(x[i] - origine, bas), 0.0) * poids[i]
        d = aire * (p * w[i] * dt * dt)
        n = wp.length(d)
        if n > pas_max:
            d = d * (pas_max / n)
        x[i] = x[i] + d


@wp.kernel
def _distance(maillage: wp.uint64, P: wp.array(dtype=wp.vec3), portee: float,
              d: wp.array(dtype=float), nrm: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_normal(maillage, P[i], portee)
    d[i] = portee
    if q.result:
        h = P[i] - wp.mesh_eval_position(maillage, q.face, q.u, q.v)
        L = wp.length(h)
        d[i] = L * q.sign
        nrm[i] = wp.mesh_eval_face_normal(maillage, q.face)
        if L > 1.0e-5:
            nrm[i] = h * (q.sign / L)


def _sphere(n):
    """n directions réparties sur la sphère (spirale de Fibonacci)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    t = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([r * np.cos(t), r * np.sin(t), z])


class Distance:
    """Distance signée à un maillage triangulé fermé (positive dehors) et normale sortante."""

    def __init__(self, points, triangles):
        self.dev = appareil()
        self.maillage = wp.Mesh(
            points=wp.array(np.ascontiguousarray(points, dtype=np.float32), dtype=wp.vec3, device=self.dev),
            indices=wp.array(np.ascontiguousarray(triangles, dtype=np.int32).ravel(), dtype=int, device=self.dev))

    def distance(self, X, portee=50.0):
        P = wp.array(np.ascontiguousarray(X, dtype=np.float32), dtype=wp.vec3, device=self.dev)
        d = wp.zeros(len(X), dtype=float, device=self.dev)
        nrm = wp.zeros(len(X), dtype=wp.vec3, device=self.dev)
        wp.launch(_distance, len(X), [self.maillage.id, P, float(portee), d, nrm], device=self.dev)
        return d.numpy().astype(float), nrm.numpy().astype(float)


# =========================================================================== scène
class Coeur:
    """Scène à résoudre. Tous les tableaux d'entrée sont NumPy (cm, g, s)."""

    def __init__(self, positions, inv_masse, pesanteur_relative=None, pesanteur=(0.0, -981.0, 0.0)):
        self.dev = appareil()
        self.n = len(positions)
        f = lambda t, dtype=float: wp.array(np.ascontiguousarray(t, dtype=np.float32), dtype=dtype, device=self.dev)  # noqa: E731
        self._f = f
        self.x = f(positions, wp.vec3)
        self.repos = f(positions, wp.vec3)
        self.x_avant = wp.zeros(self.n, dtype=wp.vec3, device=self.dev)
        self.v = wp.zeros(self.n, dtype=wp.vec3, device=self.dev)
        self.delta = wp.zeros(self.n, dtype=wp.vec3, device=self.dev)
        self.delta_fixe = wp.zeros((self.n, 3), dtype=wp.int64, device=self.dev)
        self.w = f(inv_masse)
        self.g_rel = f(np.ones(self.n) if pesanteur_relative is None else pesanteur_relative)
        self.g = wp.vec3(*[float(t) for t in pesanteur])
        self.vmax = wp.zeros(1, dtype=float, device=self.dev)
        self.ressorts = None
        self.raides = None
        self.pression = None
        self.diviseur = 1.0
        self.corps = None
        self.obstacle = None
        self.marge = None
        self.soi = None
        self.feuillets = None

    # ---------------------------------------------------------------- description
    def definir_ressorts(self, a, b, l0, k_traction, k_compression):
        i = lambda t: wp.array(np.ascontiguousarray(t, dtype=np.int32), dtype=int, device=self.dev)  # noqa: E731
        self.ressorts = (i(a), i(b), self._f(l0), self._f(k_traction), self._f(k_compression), len(a))
        compte = np.bincount(np.concatenate([a, b]), minlength=self.n)
        # diviseur commun (action = réaction) ; Jacobi reste stable jusqu'à environ la moitié
        # du nombre de contraintes par sommet
        self.diviseur = max(1.0, 0.55 * float(np.percentile(compte, 98)))

    def definir_ressorts_raides(self, a, b, l0, compression=0.02, passes=6):
        """Ressorts inextensibles en traction (membrane), résolus en Gauss-Seidel par couleurs
        (coloration gloutonne des arêtes : deux ressorts d'une couleur ne partagent aucun sommet).
        `compression` : part de l'écart corrigée par passe quand le ressort est comprimé (nombre
        ou tableau par ressort)."""
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        prises = np.zeros(self.n, dtype=np.int64)          # masque des couleurs prises par sommet
        couleur = np.empty(len(a), dtype=np.int64)
        for e in range(len(a)):
            m = int(prises[a[e]] | prises[b[e]])
            c = (~m & (m + 1)).bit_length() - 1            # premier bit libre
            couleur[e] = c
            prises[a[e]] |= 1 << c
            prises[b[e]] |= 1 << c
        ordre = np.argsort(couleur, kind="stable")
        bornes = np.concatenate([[0], np.cumsum(np.bincount(couleur))])
        i = lambda t: wp.array(np.ascontiguousarray(t, dtype=np.int32), dtype=int, device=self.dev)  # noqa: E731
        self.raides = (i(a[ordre]), i(b[ordre]), self._f(np.asarray(l0)[ordre]),
                       self._f(np.broadcast_to(np.asarray(compression, dtype=float), a.shape)[ordre]),
                       [(int(d), int(f - d)) for d, f in zip(bornes[:-1], bornes[1:]) if f > d], int(passes))

    def definir_pression(self, triangles, origine, gamma, part_volume, poids=None, depart=None):
        """Membrane remplie : le volume (compté depuis `origine`, point fixe) tend vers
        `part_volume` × volume de départ (`depart` : positions de départ, sinon les positions
        actuelles) ; `gamma` (dyn/cm³) : poids volumique du contenu."""
        T = np.ascontiguousarray(triangles, dtype=np.int32)
        X = self.x.numpy().astype(float) if depart is None else np.asarray(depart, dtype=float)
        o = np.asarray(origine, dtype=float)
        V = float(np.einsum("ij,ij->i", X[T[:, 0]] - o, np.cross(X[T[:, 1]] - o, X[T[:, 2]] - o)).sum() / 6.0)
        if V < 0:                                           # normales vers l'extérieur
            T, V = np.ascontiguousarray(T[:, ::-1]), -V
        gn = np.array([self.g[0], self.g[1], self.g[2]], dtype=float)
        bas = gn / max(np.linalg.norm(gn), 1e-9)
        self.pression = dict(
            tri=wp.array(T, dtype=wp.vec3i, device=self.dev), origine=wp.vec3(*o.tolist()),
            bas=wp.vec3(*bas.tolist()), gamma=float(gamma), cible=V * float(part_volume), p0=0.0,
            nA=wp.zeros((self.n, 3), dtype=wp.int64, device=self.dev),
            volume=wp.zeros(1, dtype=wp.int64, device=self.dev),
            poids=self._f(np.ones(self.n) if poids is None else poids), depart=V,
            gain=400.0, p_max=4.0e4, dernier=V)

    def definir_corps(self, centres, rotations, demi_axes, masses, ancres, poles, longueurs_cordon,
                      septum=0.0, rayon_cordon=0.0, marge=0.0,
                      marge_obstacle=0.0, cordon_actif=None):
        f = self._f
        nb = len(centres)
        self.corps = dict(
            c=f(centres, wp.vec3), vc=wp.zeros(nb, dtype=wp.vec3, device=self.dev),
            rot=f(rotations, wp.mat33), demi=f(demi_axes, wp.vec3), inv_m=f(1.0 / np.asarray(masses)),
            ancre=f(ancres, wp.vec3), pole=f(poles, wp.vec3), l=f(longueurs_cordon),
            cote=f(np.sign(np.asarray(centres)[:, 0])), rayon=f(np.min(demi_axes, axis=1)),
            delta=wp.zeros((nb, 3), dtype=wp.int64, device=self.dev),
            delta_obst=wp.zeros((nb, 3), dtype=wp.int64, device=self.dev),
            compte_obst=wp.zeros(nb, dtype=float, device=self.dev),
            directions=f(_sphere(96), wp.vec3),
            cordon_actif=f(np.ones(self.n) if cordon_actif is None else cordon_actif), marge_obstacle=float(marge_obstacle),
            septum=float(septum), rayon_cordon=float(rayon_cordon), marge=float(marge))

    def definir_obstacle(self, points, triangles, marge, frottement=0.3, portee=3.0):
        """`marge` (n,) : distance minimale de chaque particule à l'obstacle ; ≤ 0 : pas de contact.
        `frottement` : nombre ou tableau par particule."""
        self._maillage = wp.Mesh(points=self._f(points, wp.vec3),
                                 indices=wp.array(np.ascontiguousarray(triangles, dtype=np.int32).ravel(),
                                                  dtype=int, device=self.dev))
        self.obstacle = (self._maillage.id, float(portee),
                         self._f(np.broadcast_to(np.asarray(frottement, dtype=float), (self.n,))))
        self.marge = self._f(marge)

    def distance_obstacle(self, points):
        """Distance signée (positive dehors) et normale sortante de l'obstacle en chaque point."""
        P = self._f(points, wp.vec3)
        d = wp.zeros(len(points), dtype=float, device=self.dev)
        nrm = wp.zeros(len(points), dtype=wp.vec3, device=self.dev)
        wp.launch(_distance, len(points), [self.obstacle[0], P, self.obstacle[1], d, nrm], device=self.dev)
        return d.numpy().astype(float), nrm.numpy().astype(float)

    def definir_contact_soi(self, rayon, ecart_repos=None, periode=6, fixes=True, groupe=None):
        """Sphères de rayon `rayon` (nombre ou tableau par particule ; 0 : pas de contact) ; dans
        un même `groupe` (tableau d'entiers, 0 par défaut), les paires plus proches que
        `ecart_repos` au repos sont ignorées (voisines sur la peau). `fixes` (booléen, ou un par
        groupe) : les particules fixes repoussent aussi."""
        m = 128
        r = np.broadcast_to(np.asarray(rayon, dtype=float), (self.n,))
        e = 3.0 * r if ecart_repos is None else np.broadcast_to(np.asarray(ecart_repos, dtype=float), (self.n,))
        g = np.zeros(self.n, dtype=np.int32) if groupe is None else np.asarray(groupe, dtype=np.int32)
        fx = np.atleast_1d(np.asarray(fixes, dtype=np.int32))
        fx = np.broadcast_to(fx, (int(g.max()) + 1,)) if len(fx) == 1 else fx
        self.soi = dict(grille=wp.HashGrid(m, m, m, device=self.dev), rayon=self._f(r), r_max=float(r.max()),
                        ecart=self._f(e), groupe=wp.array(g, dtype=int, device=self.dev),
                        fixes=wp.array(np.ascontiguousarray(fx), dtype=int, device=self.dev),
                        periode=int(periode))

    def definir_feuillets(self, stations, tangentes, s0, ds, abscisses, nt, nphi, ecart, exclus, part=1.0):
        """Manchon à deux feuillets (les nt × nφ premières particules, rangées le long de l'axe
        donné par ses stations régulières) : ordre radial des feuillets tenu à chaque pas."""
        self.feuillets = dict(C=self._f(stations, wp.vec3), T=self._f(tangentes, wp.vec3), s0=float(s0),
                              ds=float(ds), a=self._f(abscisses), nt=int(nt), nphi=int(nphi),
                              ecart=float(ecart), exclus=int(exclus), part=float(part))

    # ---------------------------------------------------------------- résolution
    def resoudre(self, pas=2000, dt=1.0 / 600.0, amorti=0.985, seuil=0.02, controle=100,
                 pas_max=0.05, suivi=None, demarrage=None, forme=None):
        """Avance jusqu'à ce que la vitesse maximale (cm/s) passe sous `seuil`, ou que la forme ne
        bouge plus (presque tous les points, QUANTILE_FORME, ont bougé de moins de `forme` cm sur
        les `controle` derniers pas ; FORME par défaut, 0 : jamais), au plus `pas` pas.
        Renvoie (positions, centres des corps ou None, nombre de pas, vitesse maximale)."""
        dev = self.dev
        forme = FORME if forme is None else forme
        libres = self.w.numpy() > 0.0
        avant = None
        self.journal = []                     # (pas, vitesse maximale, mouvement de la forme)
        vmax = np.inf
        fait = 0
        maillage = self.obstacle[0] if self.obstacle else wp.uint64(0)
        portee = self.obstacle[1] if self.obstacle else 0.0
        demarrage = DEMARRAGE if demarrage is None else demarrage
        for fait in range(1, pas + 1):
            # démarrage sans élan : les pénétrations de la forme de départ se résolvent sans
            # lancer la peau (sinon elle s'envole, retombe et les feuillets se croisent)
            am = 0.0 if fait <= demarrage else amorti
            wp.launch(_predire, self.n, [self.x, self.v, self.w, self.g_rel, self.g, am, dt,
                                         self.x_avant, self.delta], device=dev)
            if self.ressorts:
                a, b, l0, kt, kc, ne = self.ressorts
                wp.launch(_ressorts, ne, [self.x, self.w, a, b, l0, kt, kc, dt, self.delta_fixe], device=dev)
                wp.launch(_appliquer_fixe, self.n, [self.x, self.w, self.delta_fixe, 1.0 / self.diviseur,
                                                    pas_max], device=dev)
            if self.raides:
                a, b, l0, comp, couleurs, passes = self.raides
                for _ in range(passes):
                    for debut, nb in couleurs:
                        wp.launch(_ressorts_raides, nb, [self.x, self.w, a, b, l0, comp, debut], device=dev)
            if self.pression:
                q = self.pression
                q["volume"].zero_()
                wp.launch(_aires, len(q["tri"]), [self.x, q["tri"], q["origine"], q["nA"], q["volume"]], device=dev)
                wp.launch(_pression, self.n, [self.x, self.w, q["nA"], q["poids"], q["p0"], q["gamma"], q["bas"],
                                              q["origine"], dt, pas_max], device=dev)
                if fait % 20 == 0:                          # p0 asservi au volume cible
                    V = float(q["volume"].numpy()[0]) / 4294967296.0
                    q["p0"] = float(np.clip(q["p0"] + q["gain"] * (q["cible"] - V) / q["cible"], -q["p_max"], q["p_max"]))
                    q["dernier"] = V
            if self.soi:
                s = self.soi
                if (fait - 1) % s["periode"] == 0:
                    s["grille"].build(self.x, 2.0 * s["r_max"])
                wp.launch(_contact_soi, self.n, [self.x, self.w, self.repos, s["grille"].id, s["rayon"],
                                                 s["r_max"], s["ecart"], s["groupe"], s["fixes"], self.delta],
                          device=dev)
                wp.launch(_appliquer, self.n, [self.x, self.w, self.delta, 1.0, pas_max], device=dev)
            if self.corps:
                k = self.corps
                wp.launch(_contact_corps, self.n, [self.x, self.w, k["c"], k["rot"], k["demi"], k["inv_m"],
                                                   k["ancre"], k["pole"], k["rayon_cordon"], k["marge"],
                                                   k["cordon_actif"], k["delta"]], device=dev)
            if self.feuillets:
                q = self.feuillets
                wp.launch(_feuillets, q["nphi"], [self.x, self.w, q["a"], q["C"], q["T"], q["s0"], q["ds"],
                                                  q["nt"], q["nphi"], q["ecart"], q["exclus"], q["part"]],
                          device=dev)
            if self.obstacle:
                wp.launch(_contact_obstacle, self.n, [self.x, self.w, self.x_avant, self.marge, maillage,
                                                      portee, self.obstacle[2]], device=dev)
            self.vmax.zero_()
            wp.launch(_vitesses, self.n, [self.x, self.x_avant, self.v, self.w, 1.0 / dt, self.vmax], device=dev)
            if self.corps:
                k = self.corps
                if self.obstacle:
                    wp.launch(_corps_obstacle, (len(k["c"]), len(k["directions"])),
                              [k["c"], k["rot"], k["demi"], k["directions"], maillage, portee,
                               k["marge_obstacle"], k["delta_obst"], k["compte_obst"]], device=dev)
                wp.launch(_corps, len(k["c"]), [k["c"], k["vc"], k["delta"], k["ancre"], k["pole"], k["l"],
                                                k["cote"], k["septum"], k["rayon"], self.g, min(amorti, 0.9), dt,
                                                k["delta_obst"], k["compte_obst"], self.vmax], device=dev)
            if fait % controle == 0:
                _suivi.verifier()                      # arrêt demandé par l'utilisateur
                vmax = float(self.vmax.numpy()[0])
                if suivi:
                    suivi(fait, vmax)
                if not np.isfinite(vmax):
                    raise FloatingPointError("cœur physique : simulation divergente")
                X_c = self.x.numpy()
                mouvement = np.inf
                if avant is not None and libres.any():
                    d = np.linalg.norm(X_c[libres] - avant[libres], axis=1)
                    mouvement = float(np.quantile(d, QUANTILE_FORME))
                    if self.corps:
                        c = self.corps["c"].numpy()
                        mouvement = max(mouvement, float(np.linalg.norm(c - avant_c, axis=1).max()))
                avant = X_c
                if self.corps:
                    avant_c = self.corps["c"].numpy()
                self.journal.append((fait, vmax, mouvement))
                # pendant le démarrage, la peau n'a pas d'élan : sa vitesse ne dit rien de l'équilibre
                if fait > demarrage and (vmax < seuil or (mouvement < forme and self._volume_juste())):
                    break
        X = self.x.numpy().astype(np.float64)
        if not np.isfinite(X).all():
            raise FloatingPointError("cœur physique : simulation divergente")
        C = self.corps["c"].numpy().astype(np.float64) if self.corps else None
        return X, C, fait, vmax

    def _volume_juste(self):
        """Le volume du sac est-il à sa cible (la pression est asservie, la forme peut sembler
        figée avant) ?"""
        q = self.pression
        return not q or abs(q["dernier"] - q["cible"]) < VOLUME_JUSTE * q["cible"]


# =========================================================================== assemblage
@dataclass
class Partie:
    """Un morceau de peau (sac, manchon…) décrit pour le cœur, indices locaux. Plusieurs
    parties sont résolues ensemble par `assembler` : mêmes pas, contacts entre elles."""
    X: np.ndarray                       # (n, 3) positions de départ
    w: np.ndarray                       # (n,) inverses des masses (0 : fixe)
    g_rel: np.ndarray                   # (n,) pesanteur relative
    repos: np.ndarray | None = None     # (n, 3) positions matérielles (exclusion du contact soi)
    ressorts: tuple | None = None       # (a, b, l0, k_t, k_c)
    raides: tuple | None = None         # (a, b, l0, compression)
    marge: np.ndarray | float = 0.0     # distance minimale à l'obstacle (≤ 0 : pas de contact)
    frottement: float = 0.3
    rayon_soi: np.ndarray | float = 0.0
    ecart_soi: np.ndarray | float = 0.0
    fixes_soi: bool = True
    pression: dict | None = None        # triangles, origine, gamma, part_volume, poids
    corps: dict | None = None           # arguments de Coeur.definir_corps (cordon_actif local)
    feuillets: dict | None = None       # arguments de Coeur.definir_feuillets (partie en tête)


def assembler(parties, pesanteur, obstacle=None, passes_raides=6):
    """Un seul `Coeur` pour toutes les parties. `obstacle` : (points, triangles) commun.
    Renvoie (coeur, décalages des parties)."""
    deb = np.concatenate([[0], np.cumsum([len(q.X) for q in parties])])
    n = int(deb[-1])
    cat = lambda f: np.concatenate([np.broadcast_to(np.asarray(f(q), dtype=float), (len(q.X),))  # noqa: E731
                                    for q in parties])
    X = np.concatenate([q.X for q in parties])
    coeur = Coeur(X, cat(lambda q: q.w), cat(lambda q: q.g_rel), pesanteur=pesanteur)
    repos = np.concatenate([q.X if q.repos is None else q.repos for q in parties])
    coeur.repos.assign(np.ascontiguousarray(repos, dtype=np.float32))

    def ressorts(cle):
        champs = [(getattr(q, cle), o) for q, o in zip(parties, deb[:-1]) if getattr(q, cle) is not None]
        if not champs:
            return None
        return [np.concatenate([np.asarray(c[k]) + (o if k < 2 else 0) for c, o in champs])
                for k in range(len(champs[0][0]))]
    r = ressorts("raides")
    if r is not None:
        coeur.definir_ressorts_raides(r[0], r[1], r[2], compression=r[3], passes=passes_raides)
    r = ressorts("ressorts")
    if r is not None:
        coeur.definir_ressorts(*r)
    if obstacle is not None:
        coeur.definir_obstacle(obstacle[0], obstacle[1], cat(lambda q: q.marge),
                               frottement=cat(lambda q: q.frottement))
    rayon = cat(lambda q: q.rayon_soi)
    if rayon.max() > 0:
        coeur.definir_contact_soi(rayon, ecart_repos=cat(lambda q: q.ecart_soi), periode=4,
                                  fixes=[int(q.fixes_soi) for q in parties],
                                  groupe=np.repeat(np.arange(len(parties)), np.diff(deb)))
    for q, o in zip(parties, deb[:-1]):
        if q.pression is not None:
            pr = dict(q.pression)
            poids = np.zeros(n)
            poids[o:o + len(q.X)] = pr.pop("poids", 1.0)
            dep = pr.pop("depart", None)
            if dep is not None:
                tout = X.copy()
                tout[o:o + len(q.X)] = dep
                dep = tout
            coeur.definir_pression(np.asarray(pr.pop("triangles")) + o, poids=poids, depart=dep, **pr)
        if q.corps is not None:
            c = dict(q.corps)
            actif = np.zeros(n)
            actif[o:o + len(q.X)] = c.pop("cordon_actif", 1.0)
            coeur.definir_corps(cordon_actif=actif, **c)
        if q.feuillets is not None:
            assert o == 0, "la partie à feuillets doit venir en tête"
            coeur.definir_feuillets(**q.feuillets)
    return coeur, deb
