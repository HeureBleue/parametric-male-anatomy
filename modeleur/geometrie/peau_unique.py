"""Peau unique : le sac du scrotum prolonge la peau de la verge, sans couture.

Anatomiquement, la peau du scrotum est la même nappe que celle de la verge : elle part du
dessous de la base de la tige (jonction péno-scrotale) et de la paroi sous la racine, puis
descend en poche autour des testicules. Il n'y a ni pli d'intersection ni changement brusque
de matériau.

Construction
------------
1. **Fenêtre de couture** sur la grille (nt × nφ) de la verge : un rectangle de la grille,
   côté ventral, qui va d'une rangée de la paroi sous la racine (bas du rectangle) à une
   rangée de la tige à « attache sous la verge » cm de la racine (haut du rectangle), sur
   ±α autour du méridien ventral. Les faces de la fenêtre sont retirées : leur bord est la
   boucle de couture (N sommets de la verge).
2. **Poche** : K anneaux de N sommets partent de cette boucle et descendent jusqu'à un pôle,
   sous le sac. Chaque méridien suit le sac simulé (scrotum.py) sur une grille sphérique
   régulière ; près de la couture, où le sac simulé débordait dans la base de la verge, il
   est remplacé par une courbe de Hermite tangente à la peau de la verge.
3. **Tissu** : la nappe entière (poche + bande de la verge autour de la couture) est une
   membrane à l'équilibre statique, résolue par descente de Gauss-Seidel par sommet
   (compilée avec Numba) :

   * étirement de chaque arête, raide en traction, presque libre en compression (la peau
     plisse au lieu de pousser) ;
   * flexion : le laplacien de chaque sommet tend vers sa valeur de repos ; près de la
     couture, la valeur de repos est nulle (peau sans pli) : la jonction devient un congé
     lisse au lieu d'une arête ;
   * pesanteur ;
   * adhérence : rappel vers le sac simulé (faible, nul près de la couture) et vers la
     surface de la verge (croissant avec la distance à la couture : loin, la peau de la
     verge est fixée) ;
   * contacts : testicules (ellipsoïdes épaissis de la chair), verge (chaîne de sphères),
     paroi pubienne ; la peau de la verge ne s'enfonce pas sous sa position de départ.

4. **Matériau continu** : l'attribut « poids_scrotum » passe de 0 (verge) à 1 (sac) en
   douceur de part et d'autre de la couture ; le rendu mélange teinte et micro-relief.
   Les rides du dartos sont ajoutées sur la poche là où la peau est comprimée.

Les sommets de la verge gardent leurs indices (la grille reste valable) ; la poche est
ajoutée après eux. Les sommets de la verge à l'intérieur de la fenêtre ne sont plus
utilisés par aucune face.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from . import fonctions as F
from .cache import CacheLRU
from .maillage import Piece, normales_sommets
from .verge import SCROTUM

try:
    import numba
    from numba import njit, prange
    # Couche de threads interne à Numba : la couche OpenMP fait grossir la mémoire du processus
    # à chaque résolution quand elle tourne dans l'interface Qt (+400 Mo en 300 réglages).
    # Avec le départ à chaud la résolution est courte : 8 fils suffisent.
    if numba.config.THREADING_LAYER == "default":
        numba.config.THREADING_LAYER = "workqueue"
    FILS = min(8, numba.config.NUMBA_NUM_THREADS)
except ImportError:          # pragma: no cover - Numba est dans requirements.txt
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]
    prange = range

K_TRACTION = 1.0
K_COMPRESSION = 0.03
K_FLEXION = 0.6
RAPPEL_SAC = 0.015
RAPPEL_VERGE = 0.6
BANDE = 1.2                # cm de verge libérés autour de la couture
ZONE_LISSE = 0.9           # cm de part et d'autre de la couture sans courbure de repos
PESANTEUR = 0.0015
COL_PAROI = 0.2           # cm : la couture descend jusqu'où le sac quitte la paroi (+ ce jeu)
EFFILE = 0.5               # largeur relative de la fenêtre côté gland
LISSAGE_POCHE = 8          # passes de Taubin sur la poche après la résolution
ENV_UNIQUE = True
NB_ENV = 300              # points par testicule pour l'enveloppe de remplissage
SEUIL_ENV = 0.6
RETRAIT = 0.5              # cm : profondeur du bord de l'enveloppe de remplissage
REMPLISSAGE = True         # volume plein entre l'attache et les testicules
GONFLE_MAX = 1.5           # cm : écart maximal que la pression peut imposer à la peau
PAS_MAX = 0.05             # cm : déplacement maximal d'un sommet par tour
PRESSION = 1.0            # poussée du tissu qui remplit le sac (× 0,3 + 1,4 plénitude)
DEBUT_RAPPEL = 2.0          # cm : sous la couture, le haut du sac ne suit pas le sac simulé
ITER_MAX = 1500            # tours au plus (départ à froid)
SEUIL_CHAUD = 0.3         # cm : écart des formes de départ au-delà duquel on part à froid
TOLERANCE = 5e-4
TOL_CHAUD = 5e-4          # idem en partant de l'équilibre précédent
TRANCHE = 50               # tours entre deux réévaluations des contacts poche / verge
JEU = 0.03                 # cm entre la poche et la surface de la verge

from . import chaud  # noqa: E402

_CACHE = CacheLRU(120 * 2**20)        # 120 Mo au plus (évincement LRU)


# =========================================================================== solveur
@njit(cache=True, inline="always")
def _maj(v, X, Xref, rappel, poids, nb_ptr, nb_idx, nb_l0, lap_ptr, lap_idx, lap0, kflex, ell_C, ell_R, ell_s, sph_ptr, sph_idx, sph_P, sph_r, plan_ptr, plan, demi_ptr, demi, pression, A, env_ptr, env, env_v):
    """Mise à jour d'un sommet (ne lit que ses voisins directs) ; renvoie son déplacement."""
    gx = 0.0
    gy = 0.0
    gz = 0.0
    H = 0.0
    # étirement (tension forte, compression souple)
    for q in range(nb_ptr[v], nb_ptr[v + 1]):
        o = nb_idx[q]
        dx = X[v, 0] - X[o, 0]
        dy = X[v, 1] - X[o, 1]
        dz = X[v, 2] - X[o, 2]
        L = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
        s = L - nb_l0[q]
        k = K_TRACTION if s > 0.0 else K_COMPRESSION
        f = k * s / L
        gx += f * dx
        gy += f * dy
        gz += f * dz
        H += k
    # flexion : laplacien vers sa valeur de repos
    m = lap_ptr[v + 1] - lap_ptr[v]
    if m > 0 and kflex[v] > 0.0:
        cx = 0.0
        cy = 0.0
        cz = 0.0
        for q in range(lap_ptr[v], lap_ptr[v + 1]):
            o = lap_idx[q]
            cx += X[o, 0]
            cy += X[o, 1]
            cz += X[o, 2]
        kb = kflex[v]
        gx += kb * (X[v, 0] - cx / m - lap0[v, 0])
        gy += kb * (X[v, 1] - cy / m - lap0[v, 1])
        gz += kb * (X[v, 2] - cz / m - lap0[v, 2])
        H += kb
    # adhérence et pesanteur
    t = rappel[v]
    # le contenu (tissu conjonctif, liquide) remplit le sac sans le gonfler en ballon :
    # la poussée s'éteint quand la peau s'est écartée de GONFLE_MAX de sa forme de repos
    pv = pression[v]
    if pv > 0.0:
        na = np.sqrt(A[v, 0] ** 2 + A[v, 1] ** 2 + A[v, 2] ** 2) + 1e-12
        ext = ((X[v, 0] - Xref[v, 0]) * A[v, 0] + (X[v, 1] - Xref[v, 1]) * A[v, 1]
               + (X[v, 2] - Xref[v, 2]) * A[v, 2]) / na
        fac = 1.0 - ext / GONFLE_MAX
        pv *= min(1.0, max(0.0, fac))
    gx += t * (X[v, 0] - Xref[v, 0]) - pv * A[v, 0]
    gy += t * (X[v, 1] - Xref[v, 1]) + poids[v] - pv * A[v, 1]
    gz += t * (X[v, 2] - Xref[v, 2]) - pv * A[v, 2]
    H += t
    # pas borné : la descente reste stable même loin de l'équilibre
    sx = gx / H
    sy = gy / H
    sz = gz / H
    ns = np.sqrt(sx * sx + sy * sy + sz * sz)
    if ns > PAS_MAX:
        sx *= PAS_MAX / ns
        sy *= PAS_MAX / ns
        sz *= PAS_MAX / ns
    px = X[v, 0] - sx
    py = X[v, 1] - sy
    pz = X[v, 2] - sz
    # contacts : testicules (projection radiale sur l'ellipsoïde)
    for e in range(ell_C.shape[0]):
        qx = px - ell_C[e, 0]
        qy = py - ell_C[e, 1]
        qz = pz - ell_C[e, 2]
        lx = (qx * ell_R[e, 0, 0] + qy * ell_R[e, 1, 0] + qz * ell_R[e, 2, 0]) / ell_s[e, 0]
        ly = (qx * ell_R[e, 0, 1] + qy * ell_R[e, 1, 1] + qz * ell_R[e, 2, 1]) / ell_s[e, 1]
        lz = (qx * ell_R[e, 0, 2] + qy * ell_R[e, 1, 2] + qz * ell_R[e, 2, 2]) / ell_s[e, 2]
        fe = np.sqrt(lx * lx + ly * ly + lz * lz)
        if 1e-9 < fe < 1.0:
            px = ell_C[e, 0] + qx / fe
            py = ell_C[e, 1] + qy / fe
            pz = ell_C[e, 2] + qz / fe
    # remplissage du sac : enveloppes convexes (attache → testicule), la peau reste dehors
    if env_v[v] > 0.0:
        for e in range(env_ptr.shape[0] - 1):
            m = -1e30
            kb = -1
            for k in range(env_ptr[e], env_ptr[e + 1]):
                dk = env[k, 0] * px + env[k, 1] * py + env[k, 2] * pz + env[k, 3]
                if dk > m:
                    m = dk
                    kb = k
            if kb >= 0 and m < 0.0:
                px -= env_v[v] * m * env[kb, 0]
                py -= env_v[v] * m * env[kb, 1]
                pz -= env_v[v] * m * env[kb, 2]
    # verge (chaîne de sphères proches)
    for q in range(sph_ptr[v], sph_ptr[v + 1]):
        c = sph_idx[q]
        dx = px - sph_P[c, 0]
        dy = py - sph_P[c, 1]
        dz = pz - sph_P[c, 2]
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        if 1e-9 < d < sph_r[c]:
            px = sph_P[c, 0] + dx * sph_r[c] / d
            py = sph_P[c, 1] + dy * sph_r[c] / d
            pz = sph_P[c, 2] + dz * sph_r[c] / d
    # paroi pubienne (plan tangent local) : z ≥ a + b x + c y
    # projection orthogonale sur le plan (relever z seul diverge quand la paroi est très pentue)
    for q in range(plan_ptr[v], plan_ptr[v + 1]):
        f_p = pz - plan[q, 0] - plan[q, 1] * px - plan[q, 2] * py
        if f_p < 0.0:
            g2 = 1.0 + plan[q, 1] * plan[q, 1] + plan[q, 2] * plan[q, 2]
            px += f_p * plan[q, 1] / g2
            py += f_p * plan[q, 2] / g2
            pz -= f_p / g2
    # peau de la verge : ne s'enfonce pas sous sa surface de départ
    for q in range(demi_ptr[v], demi_ptr[v + 1]):
        d = (px - demi[q, 0]) * demi[q, 3] + (py - demi[q, 1]) * demi[q, 4] + (pz - demi[q, 2]) * demi[q, 5]
        if d < 0.0:
            px -= d * demi[q, 3]
            py -= d * demi[q, 4]
            pz -= d * demi[q, 5]
    dd = abs(px - X[v, 0]) + abs(py - X[v, 1]) + abs(pz - X[v, 2])
    X[v, 0] = px
    X[v, 1] = py
    X[v, 2] = pz
    return dd


@njit(cache=True, parallel=True)
def _resoudre(X, Xref, libre, rappel, poids, nb_ptr, nb_idx, nb_l0, lap_ptr, lap_idx, lap0,
              kflex, ell_C, ell_R, ell_s, sph_ptr, sph_idx, sph_P, sph_r,
              plan_ptr, plan, demi_ptr, demi, iterations, fq, ft, pression, env_ptr, env, env_v,
              coul_ptr, ordre):
    """Descente de Gauss-Seidel par sommet ; renvoie le déplacement maximal du dernier tour.
    `pression` : poussée vers l'extérieur sur les faces fq (quadrangles) et ft (triangles) de la
    poche, proportionnelle à leur aire (tissu sous-cutané qui remplit le sac)."""
    n = X.shape[0]
    dmax = 0.0
    A = np.zeros((n, 3))
    depl = np.zeros(n)
    pmax = pression.max()
    for it in range(iterations):
        dmax = 0.0
        if pmax > 0.0 and it % 4 == 0:
            A[:, :] = 0.0
            for f in range(fq.shape[0]):
                a, b, c, d = fq[f, 0], fq[f, 1], fq[f, 2], fq[f, 3]
                ux = X[c, 0] - X[a, 0]; uy = X[c, 1] - X[a, 1]; uz = X[c, 2] - X[a, 2]
                vx = X[d, 0] - X[b, 0]; vy = X[d, 1] - X[b, 1]; vz = X[d, 2] - X[b, 2]
                nx = (uy * vz - uz * vy) * 0.125
                ny = (uz * vx - ux * vz) * 0.125
                nz = (ux * vy - uy * vx) * 0.125
                for w in (a, b, c, d):
                    A[w, 0] += nx; A[w, 1] += ny; A[w, 2] += nz
            for f in range(ft.shape[0]):
                a, b, c = ft[f, 0], ft[f, 1], ft[f, 2]
                ux = X[b, 0] - X[a, 0]; uy = X[b, 1] - X[a, 1]; uz = X[b, 2] - X[a, 2]
                vx = X[c, 0] - X[a, 0]; vy = X[c, 1] - X[a, 1]; vz = X[c, 2] - X[a, 2]
                nx = (uy * vz - uz * vy) / 6.0
                ny = (uz * vx - ux * vz) / 6.0
                nz = (ux * vy - uy * vx) / 6.0
                for w in (a, b, c):
                    A[w, 0] += nx; A[w, 1] += ny; A[w, 2] += nz
        # coloration : deux sommets d'une même couleur ne sont jamais voisins, chaque couleur
        # se traite donc en parallèle sur tous les cœurs (Gauss-Seidel par couleurs)
        for c in range(coul_ptr.shape[0] - 1):
            a0 = coul_ptr[c]
            for q in prange(coul_ptr[c + 1] - a0):
                v = ordre[a0 + q]
                depl[v] = _maj(v, X, Xref, rappel, poids, nb_ptr, nb_idx, nb_l0, lap_ptr, lap_idx, lap0, kflex, ell_C, ell_R, ell_s, sph_ptr, sph_idx, sph_P, sph_r, plan_ptr, plan, demi_ptr, demi, pression, A, env_ptr, env, env_v)
        dmax = depl.max()
    return dmax


def _depart_a_chaud(prec, X0, K, N, nv, boucle):
    """Déplacement de départ tiré de l'équilibre précédent (K_p, N_p, X0_p, D_p).
    Même boucle : interpolation le long des méridiens ; sinon (la couture a changé de
    longueur) chaque sommet de la poche reprend le déplacement du point de départ précédent
    le plus proche."""
    K_p, N_p, nv_p, X0_p, D = prec
    if nv_p == nv and N_p == N:
        return _reechantillonner_poche(D, K_p, K, N, nv, boucle)
    out = np.empty_like(X0)
    if nv_p == nv:
        out[:nv] = D[:nv]
    else:                       # autre résolution (aperçu ↔ complet) : verge aussi par proximité
        _, k = cKDTree(X0_p[:nv_p]).query(X0[:nv], workers=-1)
        out[:nv] = D[:nv_p][k]
    _, k = cKDTree(X0_p[nv_p:]).query(X0[nv:], workers=-1)
    out[nv:] = D[nv_p:][k]
    return out


def _reechantillonner_poche(D, K_p, K, N, nv, boucle):
    """Déplacements d'un équilibre à K_p anneaux ramenés à K anneaux (même boucle de N
    sommets) : interpolation le long de chaque méridien, de la couture (anneau 0) au pôle."""
    if K_p == K:
        return D
    anc = np.concatenate([D[boucle][None], D[nv:nv + (K_p - 1) * N].reshape(K_p - 1, N, 3),
                          np.broadcast_to(D[-1], (1, N, 3))])          # (K_p + 1, N, 3)
    u = np.arange(1, K) * K_p / K
    i = np.minimum(u.astype(int), K_p - 1)
    w = (u - i)[:, None, None]
    nouv = (1 - w) * anc[i] + w * anc[i + 1]
    out = np.empty((nv + (K - 1) * N + 1, 3))
    out[:nv] = D[:nv]
    out[nv:-1] = nouv.reshape(-1, 3)
    out[-1] = D[-1]
    return out


@njit(cache=True)
def _colorer(libre, nb_ptr, nb_idx, lap_ptr, lap_idx):
    """Coloration gloutonne des sommets libres : aucun voisin (étirement ou flexion) de même
    couleur. Renvoie (bornes par couleur, sommets rangés par couleur)."""
    n = libre.shape[0]
    coul = np.full(n, -1, dtype=np.int64)
    pris = np.full(64, -1, dtype=np.int64)
    nc = 0
    for v in range(n):
        if not libre[v]:
            continue
        for q in range(nb_ptr[v], nb_ptr[v + 1]):
            c = coul[nb_idx[q]]
            if c >= 0:
                pris[c] = v
        for q in range(lap_ptr[v], lap_ptr[v + 1]):
            c = coul[lap_idx[q]]
            if c >= 0:
                pris[c] = v
        c = 0
        while pris[c] == v:
            c += 1
        coul[v] = c
        nc = max(nc, c + 1)
    cpt = np.zeros(nc + 1, dtype=np.int64)
    for v in range(n):
        if coul[v] >= 0:
            cpt[coul[v] + 1] += 1
    ptr = np.cumsum(cpt)
    pos = ptr[:-1].copy()
    ordre = np.empty(ptr[-1], dtype=np.int64)
    for v in range(n):
        c = coul[v]
        if c >= 0:
            ordre[pos[c]] = v
            pos[c] += 1
    return ptr, ordre


# =========================================================================== construction
def _fenetre(piece, pe, sac, sc, attache, paroi):
    """Rectangle de la grille (i0, i1, j0, j1) retiré de la verge, côté ventral."""
    idx = pe["idx"]
    nt, nphi = idx.shape
    X = piece.points[idx]
    ax = pe["axial"]
    jv = nphi // 2                                   # φ = π : méridien ventral
    # début du congé de raccord (avec socle) ou de la tige (fond arrondi, sans socle)
    i_rac = int(np.argmax(ax[:, jv] >= (0.0 if paroi.presente else pe["a_p"])))
    i_rac = int(np.clip(i_rac, 4, nt - 12))
    i1 = int(np.argmax(ax[:, jv] >= pe["a_p"] + attache))
    i1 = max(i1, i_rac + 3)
    # bas : sur la paroi, sous la racine, à la hauteur où le sac s'y adosse
    centre, ay = sac.infos["centre"], sac.infos["ay"]
    y_b = centre[1] + 0.45 * ay
    L = sac.infos["lisse"]
    if paroi.presente:
        # le sac adossé à la paroi s'y fond (périnée) : la couture descend jusqu'où il la quitte
        contre = L[(L[:, 2] - paroi.z(L[:, 0], L[:, 1]) < 0.3) & (np.abs(L[:, 0]) < 1.5)]
        if len(contre):
            y_b = min(y_b, float(contre[:, 1].min()) + COL_PAROI)
    nrm = piece.normales[idx[:, jv]]
    cand = np.nonzero((np.arange(nt) < i_rac) & (nrm[:, 2] > 0.5))[0]
    if len(cand):
        i0 = int(cand[np.argmin(np.abs(X[cand, jv, 1] - y_b))])
    else:
        i0 = max(i_rac - 6, 2)
    i0 = int(np.clip(min(i0, i_rac - 2), 1, nt - 8))
    i1 = int(np.clip(i1, i0 + 3, nt - 4))
    # largeur : celle du col du sac à la hauteur du bas de la fenêtre
    demi_l = 0.5 * float(np.ptp(L[:, 0])) * 0.85
    r_b = max(float(np.hypot(X[i0, jv, 0], X[i0, jv, 1])), 1e-3)
    # la peau du sac rejoint celle de la verge sur toute la moitié ventrale de la base
    alpha = float(np.clip(demi_l / r_b, np.radians(55), np.radians(100)))
    na = int(np.clip(round(alpha / (2 * np.pi) * nphi), 2, nphi // 2 - 2))
    return i0, i1, jv - na, jv + na


def _boucle(i0, i1, j0, j1):
    """Bord du rectangle, parcouru une fois : (i, j) et voisin extérieur (i, j)."""
    pts, ext = [], []
    for j in range(j0, j1):
        pts.append((i0, j)); ext.append((i0 - 1, j - (j == j0)))
    for i in range(i0, i1):
        pts.append((i, j1)); ext.append((i - (i == i0), j1 + 1))
    for j in range(j1, j0, -1):
        pts.append((i1, j)); ext.append((i1 + 1, j + (j == j1)))
    for i in range(i1, i0, -1):
        pts.append((i, j0)); ext.append((i + (i == i1), j0 - 1))
    return np.array(pts), np.array(ext)


def _cellules(i0, i1, j0, j1):
    """Cellules de la fenêtre : pleine côté racine, effilée vers le gland (palmure
    péno-scrotale en V). Des angles droits, la poche ne peut que plisser aux coins."""
    R, L = i1 - i0, j1 - j0
    t = (np.arange(R) + 0.5) / R
    f = 1.0 - (1.0 - EFFILE) * F.rampe(t, 0.35, 1.0)
    jc = 0.5 * (j0 + j1)
    jj = np.arange(j0, j1) + 0.5
    M = np.abs(jj[None, :] - jc) < np.maximum(f * L / 2, 1.01)[:, None]
    return M


def _boucle_masque(M, i0, j0):
    """Bord orienté de l'ensemble de cellules M (lignes convexes et chevauchantes), même sens
    que le rectangle : (i, j) des sommets et voisin extérieur (i, j)."""
    suiv = {}
    cells = set(zip(*np.nonzero(M)))
    for a, b in cells:
        i, j = a + i0, b + j0
        c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        for k in range(4):
            suiv[(c[k], c[(k + 1) % 4])] = True
    bord = {u: v for (u, v) in suiv if (v, u) not in suiv}
    r0 = int(np.nonzero(M[0])[0][0])
    depart = (i0, j0 + r0)
    pts = [depart]
    while True:
        nxt = bord[pts[-1]]
        if nxt == depart:
            break
        pts.append(nxt)
    P = np.array(pts)
    d_out = np.roll(P, -1, axis=0) - P
    d_in = P - np.roll(P, 1, axis=0)
    n = np.column_stack([-d_out[:, 1] - d_in[:, 1], d_out[:, 0] + d_in[:, 0]])
    return P, P + np.sign(n)


def _meridiens(w_b, w_p, t):
    """Directions de la poche (K, N, 3) : grille sphérique de pôle w_p. Le sommet k part de
    la direction w_b[k] de la boucle ; en descendant (t de 0 à 1), sa colatitude va de celle
    de la boucle au pôle, et sa longitude passe de celle de la boucle à une longitude
    régulière (2πk/N) : les sommets serrés aux coins de la couture se répartissent, sans
    plis rayonnants."""
    nord = -w_p
    e1 = np.cross(nord, [0.0, 0.0, 1.0] if abs(nord[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nord, e1)
    theta = np.arccos(np.clip(w_b @ nord, -1, 1))
    lam = np.unwrap(np.arctan2(w_b @ e2, w_b @ e1))
    N = len(w_b)
    sens = 1.0 if lam[-1] > lam[0] else -1.0
    reg = sens * 2 * np.pi * np.arange(N) / N
    lam0 = np.angle(np.mean(np.exp(1j * (lam - reg))))
    reg = reg + lam0
    lam = reg + np.angle(np.exp(1j * (lam - reg)))           # même tour que la régulière
    t = np.asarray(t)[:, None]
    s = F.transition(np.clip(t / 0.6, 0.0, 1.0))
    th = theta[None] + t * (np.pi - theta[None])
    la = (1 - s) * lam[None] + s * reg[None]
    return (np.sin(th)[..., None] * (np.cos(la)[..., None] * e1 + np.sin(la)[..., None] * e2)
            + np.cos(th)[..., None] * nord)


def _sur_sac(sac, omega):
    """Point du sac simulé (lisse) de direction ω sur la sphère de paramétrage."""
    D, L = sac.infos["directions"], sac.infos["lisse"]
    cle = ("arbre", D.shape, D[::53].tobytes())
    arbre = _CACHE.get(cle)
    if arbre is None:
        arbre = cKDTree(D)
        _CACHE[cle] = arbre
    d, k = arbre.query(omega.reshape(-1, 3), k=4, workers=-1)
    w = 1.0 / np.maximum(d, 1e-6) ** 2
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("nk,nkj->nj", w, L[k]).reshape(omega.shape)


def construire_peau_unique(rv, sac, p, apercu=False):
    """Fusionne la verge `rv.piece` et le sac `sac` en une seule nappe. Renvoie la pièce.
    Mêmes verge, sac, réglages et départ (chaud.py) : même nappe, reprise du cache (copie)."""
    from dataclasses import astuple
    h = hashlib.blake2b(digest_size=16)
    for a in (rv.piece.points, rv.piece.normales, sac.points, np.asarray(rv.infos["spheres"][0])
              if rv.infos.get("spheres") is not None else np.zeros(0)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((astuple(p.scrotum), bool(apercu))).encode())
    locale = ("peau_unique", "piece", h.digest())
    piece = None if apercu else chaud.lire(locale)
    if piece is None:
        # calcul complet : le résultat dépend du départ (état de cette construction) ; aperçu :
        # départ depuis le modèle précédent, quel qu'il soit
        depart = _CACHE.get(("etat",)) if apercu else chaud.lire(ETAT_LOCAL)
        cle_piece = ("piece", h.digest(), chaud.empreinte(depart))
        if cle_piece in _CACHE:
            piece, etat = _CACHE[cle_piece]
        else:
            piece = _construire(rv, sac, p, apercu, depart)
            etat = piece.etat_equilibre
            _CACHE[cle_piece] = (piece, etat)
        if not apercu:
            chaud.ranger(ETAT_LOCAL, etat)
            chaud.ranger(locale, piece)
    c = piece
    out = Piece(c.nom, c.points.copy(), c.quads, c.triangles, c.normales.copy(),
                {k: v.copy() for k, v in c.attributs.items()}, c.uv, c.quads_uv, c.triangles_uv, c.grille)
    out.infos = c.infos
    return out


ETAT_LOCAL = ("peau_unique", "etat")


def _construire(rv, sac, p, apercu, prec=None):
    """`prec` : équilibre de départ (K, N, nv, X0, déplacement) ou None (à froid)."""
    from .scrotum import Paroi, _rides
    sc = p.scrotum
    verge = rv.piece
    pe = rv.infos["peau"]
    idx = pe["idx"]
    nt, nphi = idx.shape
    nv = verge.nb_sommets
    attache = float(getattr(sc, "attache_verge", 1.2))
    paroi = Paroi(rv.infos)
    i0, i1, j0, j1 = _fenetre(verge, pe, sac, sc, attache, paroi)
    M = _cellules(i0, i1, j0, j1)
    bij, eij = _boucle_masque(M, i0, j0)
    boucle = idx[bij[:, 0], bij[:, 1] % nphi]
    exterieur = idx[eij[:, 0], eij[:, 1] % nphi]
    N = len(boucle)

    # ------------------------------------------------ faces de la verge hors fenêtre
    q = np.asarray(verge.quads)
    ii, jj = np.divmod(np.arange(len(q)), nphi)
    ii = ii + 1
    dans = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
    dans[dans] = M[ii[dans] - i0, jj[dans] - j0]
    quads_v = q[~dans]
    interieur = np.zeros(nv, dtype=bool)
    Mp = np.pad(M, 1)                                    # sommet intérieur : ses 4 cellules
    tout = Mp[:-1, :-1] & Mp[:-1, 1:] & Mp[1:, :-1] & Mp[1:, 1:]      # (R+1, L+1)
    vi, vj = np.nonzero(tout)
    interieur[idx[vi + i0, (vj + j0) % nphi]] = True

    # ------------------------------------------------ poche
    Xv = verge.points
    centre = sac.infos["centre"]
    Pb = Xv[boucle]
    w_b = Pb - centre
    w_b /= np.linalg.norm(w_b, axis=1, keepdims=True)
    # pôle : à l'opposé de la direction moyenne de la boucle (la boucle l'entoure, chaque
    # méridien descend de son côté du sac)
    m = w_b.mean(axis=0)
    w_p = -m / np.linalg.norm(m)
    pas = float(np.median(np.linalg.norm(np.roll(Pb, -1, axis=0) - Pb, axis=1)))
    pas = max(pas, 0.08)
    arbre_v = cKDTree(Xv)
    Nv = verge.normales

    def proches(Y, rmax):
        """Sommet de verge le plus proche, cherché seulement jusqu'à rmax (au-delà : d = inf),
        sur tous les cœurs : la plupart des points de la poche sont loin, la recherche s'arrête
        tôt."""
        d, kv = arbre_v.query(Y, distance_upper_bound=rmax, workers=-1)
        return d, np.minimum(kv, len(Xv) - 1)

    def hors_verge(Y):
        """Hauteur au-dessus du plan tangent du sommet de verge le plus proche (> 0 dehors)."""
        d, kv = proches(Y.reshape(-1, 3), 1.5)
        h = np.einsum("ij,ij->i", Y.reshape(-1, 3) - Xv[kv], Nv[kv])
        return np.where(d < 1.5, h, d).reshape(Y.shape[:-1])

    # Méridiens du sac simulé, finement échantillonnés (paramètre t : couture → pôle).
    nt_f = 96
    tf = np.linspace(0.0, 1.0, nt_f)
    M = _sur_sac(sac, _meridiens(w_b, w_p, tf))                   # (nt_f, N, 3)
    # Le sac simulé était posé contre la base de la verge et y déborde. Chaque méridien
    # part donc de la couture par une courbe de Hermite tangente à la peau de la verge
    # (continuité de la nappe), puis rejoint le sac là où il en est sorti.
    h = hors_verge(M)
    dehors = (h > 0.25) & (np.linalg.norm(M - Pb[None], axis=2) > 0.6)
    dehors &= tf[:, None] >= 0.04
    i_j = np.where(dehors.any(axis=0), np.argmax(dehors, axis=0), nt_f // 3)
    i_j = np.minimum(i_j + 2, nt_f - 4)
    colonnes = np.arange(N)
    Q = M[i_j, colonnes]
    dQ = (M[i_j + 1, colonnes] - M[i_j - 1, colonnes]) / (tf[1] - tf[0]) / 2   # dS/dt
    # tangente de départ : dans le plan tangent de la verge, vers le point d'arrivée sur le
    # sac, inclinée vers l'extérieur (la nappe reste lisse à la couture)
    n0 = Nv[boucle]
    vers = Q - Pb
    t0 = vers - np.einsum("ij,ij->i", vers, n0)[:, None] * n0
    t0 /= np.maximum(np.linalg.norm(t0, axis=1, keepdims=True), 1e-9)
    T0 = t0 + 0.7 * n0
    T0 /= np.linalg.norm(T0, axis=1, keepdims=True)
    Lh = np.linalg.norm(Q - Pb, axis=1)
    tj = tf[i_j]
    T1 = dQ * (tj / 1.0)[:, None]                                 # dérivée par unité de u ∈ [0, 1]
    T1 *= (Lh / np.maximum(np.linalg.norm(T1, axis=1), 1e-9))[:, None]
    u = np.linspace(0, 1, 40)[:, None, None]
    h00, h10, h01, h11 = 2*u**3 - 3*u**2 + 1, u**3 - 2*u**2 + u, -2*u**3 + 3*u**2, u**3 - u**2
    Hc = h00 * Pb + h10 * (T0 * Lh[:, None]) + h01 * Q + h11 * T1   # (40, N, 3)
    # méridien complet : courbe de raccord puis sac ; abscisse curviligne
    courbes = []
    for k_ in range(N):
        C = np.concatenate([Hc[:, k_], M[i_j[k_] + 1:, k_]])
        sl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        courbes.append((C, sl))
    long_mer = float(np.median([c[1][-1] for c in courbes]))
    K = int(np.clip(round(long_mer / (1.1 * pas)), 16, 120))
    # anneaux à fraction égale de la longueur de chaque méridien
    fr = np.linspace(0, 1, K + 1)[1:-1]
    Xp = np.empty((K - 1, N, 3))
    for k_, (C, sl) in enumerate(courbes):
        cible = fr * sl[-1]
        for c in range(3):
            Xp[:, k_, c] = np.interp(cible, sl, C[:, c])
    pole = M[-1].mean(axis=0)
    nP = (K - 1) * N + 1
    base = nv
    anneau = lambda r: (boucle if r == 0 else base + (r - 1) * N + np.arange(N))  # noqa: E731
    k = np.arange(N)
    kn = (k + 1) % N
    quads_p = [np.stack([anneau(r)[k], anneau(r)[kn], anneau(r + 1)[kn], anneau(r + 1)[k]], -1)
               for r in range(K - 1)]
    quads_p = np.concatenate(quads_p)
    ip = base + nP - 1
    tris_p = np.stack([anneau(K - 1)[k], anneau(K - 1)[kn], np.full(N, ip)], -1)
    X = np.concatenate([Xv, Xp.reshape(-1, 3), pole[None]])
    # ce qui resterait dans la verge est ramené au-dessus de son plan tangent
    for _ in range(2):
        Y = X[nv:]
        d, kv = proches(Y, 1.5)
        h = np.einsum("ij,ij->i", Y - Xv[kv], Nv[kv]) - JEU
        dedans = (h < 0) & (d < 1.5)
        Y[dedans] -= h[dedans, None] * Nv[kv[dedans]]
    # orientation : une arête de la couture est parcourue en sens opposés par la face de verge
    # et par la face de poche qui la partagent (la poche parcourt boucle[0] → boucle[1])
    b0, b1 = boucle[0], boucle[1]
    meme_sens = False
    for f_ in quads_v[(quads_v == b0).any(axis=1) & (quads_v == b1).any(axis=1)]:
        i_ = int(np.nonzero(f_ == b0)[0][0])
        meme_sens = f_[(i_ + 1) % 4] == b1
    if meme_sens:
        quads_p = quads_p[:, ::-1]
        tris_p = tris_p[:, ::-1]
    quads = np.concatenate([quads_v, quads_p])
    tris = np.concatenate([np.asarray(verge.triangles), tris_p])
    n = len(X)

    # ------------------------------------------------ distance signée à la couture
    # poche : abscisse le long du méridien ; verge : distance à la boucle (négative)
    d_mer = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(
        np.concatenate([Pb[None], Xp, np.broadcast_to(pole, (1, N, 3))]), axis=0), axis=2).mean(axis=1))])
    dist = np.empty(n)
    dist[base:] = np.concatenate([np.repeat(d_mer[1:K], N), [d_mer[K]]])
    dv, _ = cKDTree(Pb).query(Xv, workers=-1)
    dist[:nv] = -dv
    dist[boucle] = 0.0

    # ------------------------------------------------ voisinages
    libre = np.zeros(n, dtype=np.bool_)
    libre[base:] = True
    libre[:nv] = (dist[:nv] > -BANDE) & ~interieur
    # seules les faces qui touchent un sommet libre comptent (la verge distale est fixe)
    fq = quads[libre[quads].any(axis=1)]
    ft = tris[libre[tris].any(axis=1)]
    aretes = np.concatenate([fq[:, [0, 1]], fq[:, [1, 2]], fq[:, [2, 3]], fq[:, [3, 0]],
                             ft[:, [0, 1]], ft[:, [1, 2]], ft[:, [2, 0]]])
    aretes = np.unique(np.sort(aretes, axis=1), axis=0)
    utile = libre[aretes[:, 0]] | libre[aretes[:, 1]]
    a2 = aretes[utile]
    src = np.concatenate([a2[:, 0], a2[:, 1]])
    dst = np.concatenate([a2[:, 1], a2[:, 0]])
    ordre = np.argsort(src, kind="stable")
    src, dst = src[ordre], dst[ordre]
    nb_ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(nb_ptr, src + 1, 1)
    nb_ptr = np.cumsum(nb_ptr)
    l0 = np.linalg.norm(X[src] - X[dst], axis=1)
    poche = src >= base
    l0[poche & (dst >= base)] *= 0.88                         # sac légèrement tendu
    # laplacien : tous les voisins (y compris fixes)
    src_l = np.concatenate([aretes[:, 0], aretes[:, 1]])
    dst_l = np.concatenate([aretes[:, 1], aretes[:, 0]])
    o = np.argsort(src_l, kind="stable")
    src_l, dst_l = src_l[o], dst_l[o]
    lap_ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(lap_ptr, src_l + 1, 1)
    lap_ptr = np.cumsum(lap_ptr)
    deg = np.maximum(np.diff(lap_ptr), 1)
    moy = np.zeros((n, 3))
    np.add.at(moy, src_l, X[dst_l])
    lap0 = X - moy / deg[:, None]
    lisse = 1.0 - F.rampe(np.abs(dist), 0.15, ZONE_LISSE)
    if paroi.presente:
        # dos du sac plaqué contre la paroi : il s'y étale à plat (pas de plis écrasés)
        contre = np.zeros(n)
        contre[base:] = 1.0 - F.rampe(X[base:, 2] - paroi.z(X[base:, 0], X[base:, 1]), 0.3, 1.0)
        lisse = np.maximum(lisse, contre)
    lap0 *= (1.0 - lisse)[:, None]
    kflex = np.full(n, K_FLEXION) * (1.0 + 4.0 * lisse)

    # ------------------------------------------------ adhérence, pesanteur
    Xref = X.copy()
    rappel = np.zeros(n)
    rappel[base:] = RAPPEL_SAC * F.rampe(dist[base:], DEBUT_RAPPEL, DEBUT_RAPPEL + 2.0)
    rappel[:nv] = RAPPEL_VERGE * F.rampe(-dist[:nv], 0.1, BANDE) ** 2 + 0.002
    g = PESANTEUR * (0.35 + 1.65 * sc.relachement)
    poids = np.zeros(n)
    poids[base:] = g

    # ------------------------------------------------ contacts
    ell_C = np.zeros((0, 3)); ell_R = np.zeros((0, 3, 3)); ell_s = np.zeros((0, 3))
    if "testicules" in sac.infos:
        C = np.asarray(sac.infos["testicules"])
        ell_C = C.copy()
        ell_R = np.repeat(np.asarray(sac.infos["rotation"])[None], len(C), axis=0)
        ell_s = np.repeat(np.asarray(sac.infos["demi_axes"])[None], len(C), axis=0)
    # Remplissage : entre l'attache sous la verge et chaque testicule, le sac contient cordons
    # et graisse. Pour chaque testicule, l'enveloppe convexe (bord de la fenêtre ∪ testicule)
    # est un volume plein où la poche ne peut pas s'enfoncer : plus de creux « aspiré » au cou.
    env_l, env_ptr = [], [0]
    env_v = np.zeros(n)
    if len(ell_C) and REMPLISSAGE:
        # seulement au-dessus des testicules : plus bas, la peau les épouse déjà, et l'appuyer
        # sur les facettes de l'enveloppe y marquerait des arêtes
        # poids progressif (une limite franche laisse un pli le long de la limite)
        env_v[base:] = (F.rampe(dist[base:], 0.05, SEUIL_ENV + 0.6)
                        * F.rampe(X[base:, 1] - ell_C[:, 1].max(), -0.5, 1.5) * 0.5)
        if paroi.presente:     # ni contre la paroi (deux contraintes opposées → pli vif)
            env_v[base:] *= F.rampe(X[base:, 2] - paroi.z(X[base:, 0], X[base:, 1]), 0.5, 2.5)
        g = np.arange(NB_ENV) + 0.5
        u = np.column_stack([np.sqrt(1 - (1 - 2 * g / NB_ENV) ** 2) * np.cos(np.pi * (1 + 5 ** 0.5) * g),
                             np.sqrt(1 - (1 - 2 * g / NB_ENV) ** 2) * np.sin(np.pi * (1 + 5 ** 0.5) * g),
                             1 - 2 * g / NB_ENV])
        # bord rentré sous la peau : la nappe s'arrondit au-dessus au lieu de casser au coin
        sel = slice(None, None, max(1, len(Pb) // 32))
        bord = Pb[sel] - RETRAIT * Nv[boucle][sel]
        # une seule enveloppe (bord ∪ testicules) : deux enveloppes séparées se coupent en
        # un creux vif que la peau marque ; en bas, le poids nul laisse le sillon entre lobes
        groupes = [ell_C.shape[0]] if ENV_UNIQUE else [1] * ell_C.shape[0]
        debut_g = np.cumsum([0] + groupes)
        for g0, g1 in zip(debut_g[:-1], debut_g[1:]):
            surf = np.vstack([C_ + (u * s_) @ R_.T
                              for C_, R_, s_ in zip(ell_C[g0:g1], ell_R[g0:g1], ell_s[g0:g1])])
            eq = ConvexHull(np.vstack([surf, bord])).equations      # n·x + d ≤ 0 dedans
            eq = eq.copy()
            eq[:, 3] -= JEU
            env_l.append(eq)
            env_ptr.append(env_ptr[-1] + len(eq))
    env = np.vstack(env_l) if env_l else np.zeros((0, 4))
    env_ptr = np.asarray(env_ptr, dtype=np.int64)
    sph = rv.infos.get("spheres")
    pts_p = np.arange(base, n)
    if sph is not None and len(sph[0]):
        Ps, rs = np.asarray(sph[0], float), np.asarray(sph[1], float) + 0.04
        voisins = cKDTree(Ps).query_ball_point(X[pts_p], float(rs.max()) + 1.2)
        listes = [np.asarray(v, dtype=np.int64) for v in voisins]
    else:
        Ps, rs, listes = np.zeros((0, 3)), np.zeros(0), [np.zeros(0, np.int64)] * len(pts_p)
    sph_ptr = np.zeros(n + 1, dtype=np.int64)
    sph_ptr[base + 1:] = np.cumsum([len(l) for l in listes])
    sph_idx = np.concatenate(listes) if listes else np.zeros(0, np.int64)
    # paroi : plan tangent local, pour la poche près de la paroi
    plan_ptr = np.zeros(n + 1, dtype=np.int64)
    plan = np.zeros((0, 3))
    if paroi.presente:
        proche = pts_p
        zp, dzx, dzy = paroi.z(X[proche, 0], X[proche, 1], derivee=True)
        a = zp + 0.05 - dzx * X[proche, 0] - dzy * X[proche, 1]
        cpt = np.zeros(n, dtype=np.int64)
        cpt[proche] = 1
        plan_ptr[1:] = np.cumsum(cpt)
        plan = np.column_stack([a, dzx, dzy])
    # peau de la verge : demi-espace au-dessus de la surface de départ
    # et la poche reste hors de la verge (plan tangent du sommet de verge le plus proche)
    bande = np.nonzero(libre[:nv])[0]
    demi_bande = np.column_stack([X[bande], Nv[bande]])

    def contacts(Y):
        """Demi-espaces : bande de verge au-dessus de sa surface de départ ; poche au-dessus du
        plan tangent du sommet de verge le plus proche (réévalués quand la poche bouge)."""
        d, kv = proches(Y[nv:], 0.8)
        proche = np.nonzero(d < 0.8)[0]
        kv = kv[proche]
        ptr = np.zeros(n + 1, dtype=np.int64)
        cpt = np.zeros(n, dtype=np.int64)
        cpt[bande] = 1
        cpt[nv + proche] = 1
        ptr[1:] = np.cumsum(cpt)
        return ptr, np.concatenate([demi_bande, np.column_stack([Xv[kv] + JEU * Nv[kv], Nv[kv]])])
    demi_ptr, demi = contacts(X)
    # poussée ∝ aire (h²) et force des ressorts ∝ h·h/R : le rapport ne dépend pas du pas
    # nulle contre la couture (sinon la poche gonfle autour d'une couture fixe et forme deux
    # bourrelets aux coins), pleine dès ~2 cm
    pression = np.zeros(n)
    pression[base:] = PRESSION * (0.9 + 1.0 * sc.plenitude) * F.rampe(dist[base:], 0.2, 2.0)
    if paroi.presente:
        # ni contre la paroi : le sac y serait écrasé en un pli vif le long du contact
        h_p = X[base:, 2] - paroi.z(X[base:, 0], X[base:, 1])
        pression[base:] *= F.rampe(h_p, 0.5, 2.5)

    # ------------------------------------------------ résolution
    # Même problème (mêmes données, même mode) : même équilibre, pris dans le cache.
    utiles = np.zeros(n, dtype=bool)
    utiles[aretes.ravel()] = True
    h = hashlib.blake2b(digest_size=16)
    for a in (X[utiles], rappel, poids, l0, kflex, ell_C, ell_s, Ps[np.unique(sph_idx)], plan, demi, env):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(bytes([bool(apercu)]))
    h.update(pression.tobytes())
    # Départ à chaud : on reprend le déplacement d'un équilibre précédent (`prec`), appliqué à
    # la nouvelle forme de départ ; quelques dizaines de tours au lieu d'une résolution complète.
    # En calcul complet, seulement depuis une forme voisine (passe précédente du cœur).
    X0 = X.copy()
    if prec is not None and not apercu:
        d_, _ = cKDTree(prec[3]).query(X0, workers=-1)
        if float(np.percentile(d_, 95)) >= SEUIL_CHAUD:
            prec = None
    h.update(chaud.empreinte(prec))
    empreinte = ("resultat", h.digest())
    cle = ("etat",)                    # dernier équilibre (départ de l'aperçu suivant)
    if empreinte in _CACHE:
        X[libre], dmax, iterations, etat = _CACHE[empreinte]
    else:
        if prec is not None:
            try:
                D0 = _depart_a_chaud(prec, X0, K, N, nv, boucle)
                if D0.shape != X0.shape or not np.isfinite(D0).all():
                    raise ValueError("état précédent incompatible")
                X[libre] += D0[libre]
            except (ValueError, IndexError):       # départ à froid
                prec = None
        # aperçu : quelques dizaines de tours depuis l'équilibre précédent ; sans état précédent,
        # une résolution courte (l'aperçu n'est qu'indicatif, le calcul complet suit au relâchement)
        if apercu:
            iterations = 60 if prec is not None else 200
        else:
            iterations = ITER_MAX
        fq_p, ft_p = quads_p.astype(np.int64), tris_p.astype(np.int64)
        nb_i, lap_i = dst.astype(np.int64), dst_l.astype(np.int64)
        coul_ptr, ordre = _colorer(libre, nb_ptr, nb_i, lap_ptr, lap_i)
        try:
            numba.set_num_threads(FILS)
        except NameError:          # pragma: no cover - sans Numba
            pass
        borne = 2.0 * float(np.ptp(X0, axis=0).max())   # au-delà : la simulation a divergé
        fait = 0
        while fait < iterations:
            tranche = min(TRANCHE, iterations - fait)
            dmax = _resoudre(X, Xref, libre, rappel, poids, nb_ptr, nb_i, l0, lap_ptr,
                             lap_i, lap0, kflex, ell_C, ell_R, ell_s, sph_ptr, sph_idx,
                             Ps, rs, plan_ptr, plan, demi_ptr, demi, tranche, fq_p, ft_p, pression,
                             env_ptr, env, env_v, coul_ptr, ordre)
            fait += tranche
            if not (np.isfinite(dmax) and np.isfinite(X).all()
                    and np.abs(X - X0).max() < borne):
                if prec is None:
                    raise FloatingPointError("simulation de la peau divergente")
                # départ à chaud divergent (état précédent trop éloigné) : on repart à froid
                X[:] = X0
                prec = None
                iterations = 200 if apercu else ITER_MAX
                fait = 0
                demi_ptr, demi = contacts(X)
                continue
            demi_ptr, demi = contacts(X)
            if dmax < (TOLERANCE if prec is None else TOL_CHAUD) and not apercu:
                break                              # équilibre atteint
        iterations = fait
        etat = (K, N, nv, X0, X - X0)
        _CACHE[cle] = etat
        _CACHE[empreinte] = (X[libre].copy(), dmax, iterations, etat)

    # ------------------------------------------------ lissage de Taubin de la poche
    # Les plis de compression plus fins que deux mailles ne sont que du crénelage : un lissage
    # sans retrait (λ/μ) les arrondit sans effacer les plis plus larges ni gonfler le sac.
    lis = np.zeros(n, dtype=bool)
    lis[base:] = dist[base:] > 0.05
    if LISSAGE_POCHE and lis.any():
        deg = np.diff(nb_ptr).astype(float)
        ok = lis & (deg > 0)
        for it in range(2 * LISSAGE_POCHE):
            moy = np.add.reduceat(X[dst], nb_ptr[:-1].clip(max=len(dst) - 1), axis=0)
            moy = moy / np.maximum(deg, 1)[:, None]
            f_ = 0.5 if it % 2 == 0 else -0.53
            X[ok] += f_ * (moy[ok] - X[ok])
        # pôle : un seul sommet pour N triangles, il fait une pointe s'il bouge seul ; on le
        # replace dans le prolongement des deux derniers anneaux
        c1 = X[n - 1 - N:n - 1].mean(axis=0)
        c2 = X[n - 1 - 2 * N:n - 1 - N].mean(axis=0)
        X[n - 1] = c1 + 0.5 * (c1 - c2)
        # ne pas rentrer dans les testicules ni dans la verge
        for C_, R_, s_ in zip(ell_C, ell_R, ell_s):
            q_ = (X[base:] - C_) @ R_ / s_
            fe = np.linalg.norm(q_, axis=1)
            dedans = (fe < 1.0) & (fe > 1e-9)
            X[base:][dedans] = C_ + ((q_[dedans] / fe[dedans, None]) * s_) @ R_.T

    # ------------------------------------------------ compression → rides du dartos
    Lc = np.linalg.norm(X[src] - X[dst], axis=1)
    comp_a = np.maximum(1.0 - Lc / l0, 0.0)
    comp = np.zeros(n)
    np.add.at(comp, src, comp_a)
    comp /= np.maximum(np.diff(nb_ptr), 1)
    Nrm = normales_sommets(X, quads, tris)[base:]
    w_sac = F.rampe(dist[base:], 0.4, 2.6)
    poids_r = np.zeros(n)
    poids_r[base:] = np.clip(0.55 + 0.45 * sc.contraction + 6.0 * comp[base:], 0.0, 1.0) * w_sac ** 2
    rides, profil_p = _rides(X[base:], Nrm, centre, sc, poids_r[base:])
    profil = np.zeros(n)
    profil[base:] = profil_p
    loc = X[base:] - centre
    raphe = 0.04 * sc.sillon * F.gaussienne(loc[:, 0], max(0.14, 2.0 * pas)) * (1.0 - F.rampe(loc[:, 1] / sac.infos["ay"], -0.2, 0.6))
    X[base:] += Nrm * ((rides + raphe) * w_sac)[:, None]
    # passe finale : aucun sommet de la poche (hors première bande) dans la verge
    loin = np.nonzero(dist[base:] > 0.3)[0] + base
    for _ in range(2):
        d, kv = proches(X[loin], 0.8)
        hh = np.einsum("ij,ij->i", X[loin] - Xv[kv], Nv[kv]) - JEU
        m_ = (hh < 0) & (d < 0.8)
        X[loin[m_]] -= hh[m_, None] * Nv[kv[m_]]

    # ------------------------------------------------ pièce et attributs
    att = {}
    for cle_a, v in verge.attributs.items():
        v = np.asarray(v)
        out = np.zeros((n,) + v.shape[1:], dtype=v.dtype)
        out[:nv] = v
        att[cle_a] = out
    att["region"][base:] = SCROTUM
    att["axial"][base:] = -1.0
    if "avant_sillon" in att:
        att["avant_sillon"][base:] = 99.0           # poche : loin du sillon
    att["poids_scrotum"] = F.transition(np.clip((dist + 0.8) / 2.6, 0.0, 1.0))
    pli = np.zeros(n)
    pli[base:] = np.clip(-profil[base:] * poids_r[base:] * sc.rides, -1.0, 1.0)
    att["pli"] = pli
    uv, quv, tuv = verge.uv, verge.quads_uv, verge.triangles_uv
    if uv is not None:
        # poche : (k / N, −r / K), à côté de la grille de la verge
        rr, kk = np.meshgrid(np.arange(K + 1), np.arange(N + 1), indexing="ij")
        uv_p = np.stack([kk / N, -rr / K], -1).reshape(-1, 2)
        o_uv = len(uv)
        uvi = o_uv + np.arange((K + 1) * (N + 1)).reshape(K + 1, N + 1)
        ku = np.arange(N)
        quv_p = np.concatenate([np.stack([uvi[r, ku], uvi[r, ku + 1], uvi[r + 1, ku + 1], uvi[r + 1, ku]], -1)
                                for r in range(K - 1)])
        tuv_p = np.stack([uvi[K - 1, ku], uvi[K - 1, ku + 1], uvi[K, ku]], -1)
        if quads_p[0, 0] != anneau(0)[0]:          # orientation inversée plus haut
            quv_p, tuv_p = quv_p[:, ::-1], tuv_p[:, ::-1]
        uv = np.concatenate([uv, uv_p])
        quv = np.concatenate([np.asarray(quv)[~dans], quv_p])
        tuv = np.concatenate([np.asarray(tuv), tuv_p])
    piece = Piece("verge", X, quads, tris, attributs=att, uv=uv, quads_uv=quv, triangles_uv=tuv,
                  grille=verge.grille)
    piece.calculer_normales()
    piece.infos = {**getattr(sac, "infos", {}), "peau_unique": {
        "fenetre": (i0, i1, j0, j1), "anneaux": K, "boucle": N, "iterations": iterations,
        "deplacement_final": float(dmax), "debut_poche": base, "sommets_boucle": boucle}}
    piece.etat_equilibre = etat        # départ à chaud des résolutions suivantes (chaud.py)
    return piece
