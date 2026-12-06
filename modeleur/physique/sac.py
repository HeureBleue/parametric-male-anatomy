"""Peau du scrotum sur le cœur physique unifié (coeur.py).

Entrée : la nappe « peau unique » (peau_unique.py), dont la poche (anneaux de N sommets de la
couture au pôle) sert de maillage et de forme de départ. La poche est simulée à nouveau comme
un vrai objet :

* **peau** : membrane presque inextensible (E·h ≈ 10⁵ dyn/cm), qui plisse en compression, avec
  une raideur de flexion réaliste (D = E·h³/12 : pas de pli de pesanteur sous le centimètre) ;
  sa surface de repos dépasse celle de la forme de départ (peau lâche), d'autant moins que le
  dartos est contracté ;
* **dartos** : fibres le long du raphé (direction sagittale), qui ne font que tirer. En se
  contractant, elles froncent la peau en rides transversales : les rides sont un flambage de la
  membrane, pas un motif ajouté ;
* **testicules** : ellipsoïdes rigides suspendus à leurs cordons (longueur maximale), posés
  dans la peau ; le cordon remplit le col du sac ;
* **obstacle** : toute la surface de la verge et du pubis (maillage triangulé, distance
  signée) : la poche ne traverse ni la tige qui pend, ni le périnée, ni les cuisses ;
* **contact de la peau avec elle-même** (plis, sillon entre les deux lobes) ;
* **pesanteur** de direction quelconque (posture).

Les deux premiers anneaux (couture) restent fixes : la nappe reste tangente à la peau de la
verge. La topologie ne change pas : seuls les sommets de la poche bougent.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial import cKDTree

from ..geometrie import fonctions as F
from ..geometrie.cache import CacheLRU

PESANTEUR = 981.0             # cm/s²
DENSITE = 1.1                 # g/cm³
EPAISSEUR_PEAU = 0.18         # cm : peau + dartos
MODULE = 5.0e5                # dyn/cm² (0,05 MPa) : peau à faible étirement
COMPRESSION = 0.12            # raideur relative de la membrane en compression
CISAILLEMENT = 0.35           # raideur relative des diagonales
MASSE_TESTICULE = 20.0        # g
MASSE_INERTE = 0.2            # g par particule (convergence ; sans effet sur l'équilibre)
POIDS_CONTENU = 500.0         # dyn/cm³ : poids volumique du contenu porté par la peau (plénitude 0,6)
VOLUME = 0.93                 # volume du sac / volume de la forme de départ (plénitude 0)
EXCES_PEAU = 0.05             # allongement de repos de la peau lâche (dartos relâché) : rides souples
PAS_FIBRE = 0.34              # cm : portée d'une fibre du dartos (≈ demi-longueur d'onde des rides)
RETRAIT_DARTOS = 0.45         # raccourcissement des fibres à contraction 1
RAIDEUR_DARTOS = 2.0          # raideur des fibres, relative à la membrane
RAYON_CORDON = 0.55           # cm
ADHERENCE_COL = 0.002         # raideur du rappel de la peau du col, relative à la membrane
COL_DEBUT, COL_FIN = 1.0, 3.5 # cm depuis la couture : le col (pas de pression, peau tenue)
FLEXION_COL = 8.0             # la peau du col, doublée des enveloppes des cordons, plie moins
LISSAGE_COL = 600             # passes de diffusion de la forme de départ du col
LISSAGE_DEBUT, LISSAGE_FIN = 3.0, 6.0   # cm depuis la couture
PAS_QUALITE = (1500, 6000, 12000)      # pas au plus, selon la qualité (brouillon, normal, fin)
ANNEAUX_FIXES = 2
BRUIT = 0.004                 # cm : amorce du flambage (déterministe)

_CACHE = CacheLRU(60 * 2**20)


def pesanteur(posture) -> np.ndarray:
    """Vecteur pesanteur (cm/s², repère du modèle : y vers la tête, z vers l'avant du sujet).
    Debout : −y. `gravite_inclinaison` bascule vers le dos (90° : couché sur le dos),
    `gravite_roulis` vers le côté."""
    a = np.radians(float(getattr(posture, "gravite_inclinaison", 0.0)))
    r = np.radians(float(getattr(posture, "gravite_roulis", 0.0)))
    g = np.array([np.sin(r) * np.cos(a), -np.cos(a) * np.cos(r), -np.sin(a)])
    return PESANTEUR * g


def surface_fermee(piece):
    """Poche de la nappe « peau unique » fermée par un couvercle à la couture : (points,
    triangles orientés vers l'extérieur). Sert d'obstacle à la tige (distance signée)."""
    pu = piece.infos["peau_unique"]
    base, K, N = pu["debut_poche"], pu["anneaux"], pu["boucle"]
    X = np.concatenate([piece.points[np.asarray(pu["sommets_boucle"])],
                        piece.points[base:base + (K - 1) * N + 1]])
    X = np.concatenate([X, X[:N].mean(axis=0)[None]])
    G = np.arange(K * N).reshape(K, N)
    i_pole, i_cap = K * N, K * N + 1
    k = np.arange(N)
    kn = (k + 1) % N
    T = np.concatenate([
        np.stack([G[:-1, k], G[:-1, kn], G[1:, kn]], -1).reshape(-1, 3),
        np.stack([G[:-1, k], G[1:, kn], G[1:, k]], -1).reshape(-1, 3),
        np.stack([G[-1, k], G[-1, kn], np.full(N, i_pole)], -1),
        np.stack([G[0, kn], G[0, k], np.full(N, i_cap)], -1)])
    V = np.einsum("ij,ij->i", X[T[:, 0]], np.cross(X[T[:, 1]], X[T[:, 2]])).sum()
    return X, (T if V > 0 else T[:, ::-1])


def _ancres(sc, sac_infos):
    """Anneaux inguinaux (mêmes positions que scrotum.Simulation)."""
    from ..geometrie.scrotum import _geometrie_lobes, _rotation_testicule
    ecart, ax, ay, az, dy = _geometrie_lobes(sc)
    centre = np.asarray(sac_infos["centre"])
    cx = min(ecart + 0.15 * ax, ax)
    haut = centre[1] + ay + 1.2
    pole = _rotation_testicule() @ np.array([0.0, 0.5 * sc.testicule_longueur, 0.0])
    return np.array([[+cx * 0.8, haut, -0.6], [-cx * 0.8, haut, -0.6]]), pole


def _grille(piece, X0=None):
    """Particules de la poche (boucle de couture, anneaux, pôle) : (X0, G, i_pole, dist, K, N)."""
    pu = piece.infos["peau_unique"]
    base, K, N = pu["debut_poche"], pu["anneaux"], pu["boucle"]
    n_p = (K - 1) * N + 1
    G = np.empty((K, N), dtype=np.int64)              # indices locaux par (anneau, colonne)
    G[0] = np.arange(N)
    G[1:] = N + np.arange((K - 1) * N).reshape(K - 1, N)
    i_pole = N + (K - 1) * N
    if X0 is None:
        X0 = np.concatenate([piece.points[np.asarray(pu["sommets_boucle"])], piece.points[base:base + n_p]])
    n = len(X0)
    grille = X0[G]                                     # (K, N, 3)
    # distance à la couture le long des méridiens
    pas_m = np.linalg.norm(np.diff(grille, axis=0), axis=2)
    dist = np.zeros(n)
    dist[G[1:]] = np.cumsum(pas_m, axis=0)
    dist[i_pole] = dist[G[-1]].mean() + np.linalg.norm(grille[-1] - X0[i_pole], axis=1).mean()
    return X0, G, i_pole, dist, K, N


def _appliquer(piece, X, C, resume, depart):
    """Range l'équilibre de la poche dans `piece` (en place)."""
    pu = piece.infos["peau_unique"]
    base, K, N = pu["debut_poche"], pu["anneaux"], pu["boucle"]
    n_p = (K - 1) * N + 1
    pts = piece.points.copy()
    pts[base:base + n_p] = X[N:N + n_p]
    piece.points = pts
    piece.calculer_normales()
    piece.infos = {**piece.infos, "testicules": piece.infos["testicules"] if C is None else C.copy(),
                   "coeur": resume, "coeur_depart": depart}
    if "pli" in piece.attributs:
        pli = piece.attributs["pli"].copy()
        pli[base:] = 0.0                               # le relief est réel : pas de teinte de pli ajoutée
        piece.attributs["pli"] = pli


def resimuler(piece, rv, p, suivi=None, pas=None, chaud=None):
    """Remplace la poche de `piece` (en place) par son équilibre physique. Renvoie un résumé.
    `chaud` : une poche déjà résolue (même maillage, forme voisine, passe précédente du cœur) ;
    la résolution part de son déplacement d'équilibre au lieu de la forme de départ."""
    sc = p.scrotum
    X0, G, i_pole, dist, K, N = _grille(piece)
    depart = {"X0": X0, "testicules": np.asarray(piece.infos["testicules"], dtype=float).copy()}
    D = _deplacement(chaud, X0, N, K) if chaud is not None else None

    cle = hashlib.blake2b(digest_size=16)
    from dataclasses import astuple
    g = pesanteur(p.posture)
    for a_ in (X0, rv.piece.points, np.asarray(piece.infos["testicules"]), g):
        cle.update(np.ascontiguousarray(a_).tobytes())
    cle.update(repr((astuple(sc), pas)).encode())
    if D is not None:
        for a_ in D:
            cle.update(np.ascontiguousarray(a_).tobytes())
    cle = cle.digest()
    if cle in _CACHE:
        X, C, resume = _CACHE[cle]
    else:
        X, C, resume = _resoudre(X0, G, i_pole, dist, K, N, sc, piece, rv, g, suivi,
                                 pas or PAS_QUALITE[int(np.clip(sc.qualite, 0, 2))], D)
        _CACHE[cle] = (X, C, resume)
    _appliquer(piece, X, C, resume, depart)
    return resume


def _deplacement(chaud, X0, N, K):
    """Déplacement d'équilibre de la poche `chaud` (peau, testicules), reporté sur la nouvelle
    poche (forme de départ `X0`) : le maillage change un peu d'une passe à l'autre, chaque point
    prend la moyenne pondérée du déplacement de ses 4 voisins de départ les plus proches."""
    dep = chaud.infos.get("coeur_depart")
    pu = chaud.infos.get("peau_unique")
    if dep is None or pu is None:
        return None
    base, n_q = pu["debut_poche"], (pu["anneaux"] - 1) * pu["boucle"] + 1
    Y0 = dep["X0"][pu["boucle"]:pu["boucle"] + n_q]
    D = chaud.points[base:base + n_q] - Y0
    n_p = (K - 1) * N + 1
    d, j = cKDTree(Y0).query(X0[N:N + n_p], k=4, workers=-1)
    w = 1.0 / np.maximum(d, 1e-3)
    w /= w.sum(axis=1, keepdims=True)
    return (np.einsum("ik,ikc->ic", w, D[j]),
            np.asarray(chaud.infos["testicules"], dtype=float) - dep["testicules"])


def partie_conjointe(piece, rv, p):
    """La poche déjà simulée (resimuler), redécrite pour une résolution conjointe avec une autre
    peau (le manchon de la verge) : même description que la résolution seule, départ à chaud
    depuis son équilibre. Renvoie (partie, appliquer(Xs, C, cœur, pas, vitesse))."""
    depart = piece.infos.get("coeur_depart")
    if depart is None:
        return None
    X0, G, i_pole, dist, K, N = _grille(piece, depart["X0"])
    origine = type("Infos", (), {"infos": {**piece.infos, "testicules": depart["testicules"]}})()
    partie, fin = _partie(X0, G, i_pole, dist, K, N, p.scrotum, origine, rv)
    # départ à chaud : peau et testicules à leur équilibre
    pu = piece.infos["peau_unique"]
    base, n_p = pu["debut_poche"], (K - 1) * N + 1
    partie.X = partie.X.copy()
    partie.X[N:N + n_p] = piece.points[base:base + n_p]
    partie.corps = {**partie.corps, "centres": np.asarray(piece.infos["testicules"], dtype=float)}

    def appliquer(Xs, C, coeur, fait, vmax):
        X, C, resume = fin(Xs, C, coeur, fait, vmax)
        _appliquer(piece, X, C, resume, depart)
        return resume
    # bord de couture : les anneaux fixes de la poche (boucle sur la verge et premier anneau)
    bord = G[:ANNEAUX_FIXES].ravel()
    return partie, appliquer, (bord, 1.0 / MASSE_INERTE)


def _resoudre(X0, G, i_pole, dist, K, N, sc, piece, rv, g, suivi, pas_max=6000, chaud=None):
    from .coeur import assembler
    partie, fin = _partie(X0, G, i_pole, dist, K, N, sc, piece, rv)
    if chaud is not None:                  # départ à chaud (resimuler)
        n_p = (K - 1) * N + 1
        idx = N + np.nonzero(partie.w[N:N + n_p] > 0)[0]
        partie.X = partie.X.copy()
        partie.X[idx] += chaud[0][idx - N]
        partie.corps = {**partie.corps, "centres": partie.corps["centres"] + chaud[1]}
    corps = rv.piece
    coeur, _ = assembler([partie], g, obstacle=(corps.points, corps.tous_triangles()))
    X, C, fait, vmax = coeur.resoudre(pas=pas_max, seuil=0.5, amorti=0.992, suivi=suivi)
    return fin(X, C, coeur, fait, vmax)


def _partie(X0, G, i_pole, dist, K, N, sc, piece, rv):
    """La poche décrite pour le cœur (coeur.Partie) et la fonction qui en tire le résultat
    (positions de la peau, centres des testicules, résumé)."""
    from .coeur import Distance, Partie
    # La forme de départ (peau_unique.py) peut porter près du col une languette de peau coincée
    # entre la tige et le sac ; la peau au repos en serait trop grande. On repart d'un col lissé
    # (diffusion sur la grille, couture fixe, sans effet au-delà de LISSAGE_FIN).
    X0 = X0.copy()
    poids_l = (1.0 - F.rampe(dist[G], LISSAGE_DEBUT, LISSAGE_FIN))[..., None]
    poids_l[:ANNEAUX_FIXES] = 0.0
    g_ = X0[G]
    for _ in range(LISSAGE_COL):
        moy = 0.25 * (np.roll(g_, 1, axis=1) + np.roll(g_, -1, axis=1))
        moy[1:-1] += 0.25 * (g_[:-2] + g_[2:])
        moy[0] += 0.5 * g_[0]
        moy[-1] += 0.25 * (g_[-2] + g_[-1])
        g_ = g_ + 0.6 * poids_l * (moy - g_)
    X0[G] = g_
    n = len(X0)
    n_peau0 = n
    k = np.arange(N)
    kn = (k + 1) % N
    # ------------------------------------------------ ressorts
    listes = []          # (a, b, type) : 0 arête, 1 diagonale, 2 flexion

    def ajouter(a, b, t):
        listes.append(np.column_stack([np.ravel(a), np.ravel(b), np.full(np.size(a), t)]))
    # Vers le pôle, les anneaux se resserrent : les ressorts autour sautent `saut` colonnes pour
    # garder une longueur de l'ordre du pas (sinon des ressorts minuscules et raides vibrent).
    grille0 = X0[G]
    pas_long = float(np.median(np.linalg.norm(np.diff(grille0, axis=0), axis=2)))
    cote = np.linalg.norm(grille0[:, kn] - grille0[:, k], axis=2).mean(axis=1)
    saut = np.clip(np.round(0.7 * pas_long / np.maximum(cote, 1e-6)), 1, N // 6).astype(int)
    for r_ in range(K):
        s_ = int(saut[r_])
        ajouter(G[r_, k], G[r_, (k + s_) % N], 0)              # autour
        ajouter(G[r_, k], G[r_, (k + 2 * s_) % N], 2)
        if r_ < K - 1:
            ajouter(G[r_, k], G[r_ + 1, (k + s_) % N], 1)
            ajouter(G[r_, (k + s_) % N], G[r_ + 1, k], 1)
    ajouter(G[:-1], G[1:], 0)                                  # le long
    ajouter(G[:-2], G[2:], 2)
    ajouter(G[-1], np.full(N, i_pole), 0)
    ajouter(G[-1, k], G[-1, (k + N // 2) % N], 2)              # à travers le pôle
    A = np.concatenate(listes)
    a, b, typ = A[:, 0], A[:, 1], A[:, 2]
    L = np.linalg.norm(X0[a] - X0[b], axis=1)
    garde = L > 1e-6
    a, b, typ, L = a[garde], b[garde], typ[garde], L[garde]

    h = EPAISSEUR_PEAU
    pas = float(np.median(L[typ == 0]))
    # peau lâche : surface de repos plus grande que la forme de départ, sauf près de la couture
    lache = EXCES_PEAU * (1.0 - sc.contraction) * F.rampe(0.5 * (dist[a] + dist[b]), 0.3, 2.0)
    l0 = L * (1.0 + lache)
    Eh = MODULE * h
    D = MODULE * h**3 / 12.0                                   # rigidité de flexion (dyn·cm)
    k_t = np.where(typ == 0, Eh, np.where(typ == 1, CISAILLEMENT * Eh, D / pas**2))
    col = 1.0 - F.rampe(0.5 * (dist[a] + dist[b]), COL_FIN, COL_FIN + 2.0)      # 1 au col, 0 plus bas
    k_c = np.where(typ == 0, COMPRESSION * Eh, np.where(typ == 1, CISAILLEMENT * COMPRESSION * Eh * (1.0 - col),
                                                        D / pas**2 * (1.0 + FLEXION_COL * col)))
    k_t = np.where(typ == 2, k_t * (1.0 + FLEXION_COL * col), k_t)

    # ------------------------------------------------ fibres du dartos (le long du raphé)
    centre = np.asarray(piece.infos["centre"])
    r = X0 - centre
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
    t = np.cross(np.array([1.0, 0.0, 0.0]), r)                 # direction sagittale sur la surface
    force = np.linalg.norm(t, axis=1)
    t /= np.maximum(force[:, None], 1e-9)
    arbre = cKDTree(X0)
    d_f, j_f = arbre.query(X0 + PAS_FIBRE * t)
    i_f = np.arange(n)
    ok = (d_f < 0.5 * PAS_FIBRE) & (j_f != i_f) & (dist > 0.4) & (dist[j_f] > 0.4)
    i_f, j_f = i_f[ok], j_f[ok]
    L_f = np.linalg.norm(X0[i_f] - X0[j_f], axis=1)
    poids_f = force[i_f] * F.rampe(dist[i_f], 0.4, 2.0)
    l0_f = L_f * (1.0 - RETRAIT_DARTOS * sc.contraction * poids_f)
    k_f = RAIDEUR_DARTOS * Eh * (0.3 + sc.contraction) * poids_f * (pas / PAS_FIBRE)
    a = np.concatenate([a, i_f])
    b = np.concatenate([b, j_f])
    l0 = np.concatenate([l0, l0_f])
    k_t = np.concatenate([k_t, k_f])
    k_c = np.concatenate([k_c, np.zeros(len(i_f))])

    # ------------------------------------------------ cloison médiane : le raphé est retenu
    # vers la racine (le sillon entre les deux lobes vient de cette attache, pas d'un motif)
    racine = X0[G[0]].mean(axis=0)
    i_r = np.nonzero((np.abs(X0[:, 0]) < 0.75 * pas) & (dist > 1.5))[0]
    if len(i_r) and sc.sillon > 0:
        # particule fixe ajoutée à la racine
        X0 = np.concatenate([X0, racine[None]])
        dist = np.concatenate([dist, [0.0]])
        i_rac = n
        n += 1
        d_r = np.linalg.norm(X0[i_r] - racine, axis=1)
        a = np.concatenate([a, i_r])
        b = np.concatenate([b, np.full(len(i_r), i_rac)])
        l0 = np.concatenate([l0, d_r * (1.0 - 0.07 * sc.sillon)])
        # la cloison s'installe progressivement sous la couture (un départ net y creuse la peau)
        k_t = np.concatenate([k_t, 0.5 * Eh * F.rampe(dist[i_r], 1.5, 3.0)])
        k_c = np.concatenate([k_c, np.zeros(len(i_r))])
    else:
        i_rac = None

    # ------------------------------------------------ col : la peau y est tenue aux tissus
    # sous-jacents (dartos sur les enveloppes des cordons) : rappel souple vers sa position de
    # départ, qui s'efface en descendant ; ce n'est pas un ballon libre
    n_reel = n
    i_a = np.nonzero((dist[:n_peau0] > 0.0) & (dist[:n_peau0] < COL_FIN))[0]
    k_a = ADHERENCE_COL * Eh * (1.0 - F.rampe(dist[i_a], COL_DEBUT, COL_FIN))
    X0 = np.concatenate([X0, X0[i_a]])
    dist = np.concatenate([dist, np.zeros(len(i_a))])
    a = np.concatenate([a, i_a])
    b = np.concatenate([b, n + np.arange(len(i_a))])
    l0 = np.concatenate([l0, np.zeros(len(i_a))])
    k_t = np.concatenate([k_t, k_a])
    k_c = np.concatenate([k_c, np.zeros(len(i_a))])
    n += len(i_a)

    # ------------------------------------------------ masses, départ
    aire = pas**2
    w = np.full(n, 1.0 / MASSE_INERTE)
    w[G[:ANNEAUX_FIXES].ravel()] = 0.0
    w[i_pole] /= N / 6.0                                       # le pôle porte N ressorts
    w[n_peau0:] = 0.0                                          # racine de la cloison, ancres du col
    g_rel = np.full(n, DENSITE * h * aire / MASSE_INERTE)
    X = X0.copy()
    bruit = np.random.default_rng(7).normal(0.0, BRUIT, size=(n, 3))
    X[w > 0] += bruit[w > 0] * F.rampe(dist[w > 0], 0.3, 1.5)[:, None]

    raide = np.zeros(len(a), dtype=bool)
    raide[:len(typ)] = (typ == 0) & (a[:len(typ)] != i_pole) & (b[:len(typ)] != i_pole)
    # col : la peau, épaisse, absorbe un surplus dans son plan (micro-plis) au lieu de faire un
    # rouleau : aucune résistance à la compression près de la couture, normale plus bas
    comp = (COMPRESSION / 6.0) * F.rampe(0.5 * (dist[a[raide]] + dist[b[raide]]), COL_FIN, COL_FIN + 2.0)

    # ------------------------------------------------ contenu : poche remplie, plus lourde en bas
    tri = np.concatenate([
        np.stack([G[:-1, k], G[:-1, kn], G[1:, kn]], -1).reshape(-1, 3),
        np.stack([G[:-1, k], G[1:, kn], G[1:, k]], -1).reshape(-1, 3),
        np.stack([G[-1, k], G[-1, kn], np.full(N, i_pole)], -1)])
    n_peau = N + (K - 1) * N + 1

    # ------------------------------------------------ testicules et cordons
    C0 = np.asarray(piece.infos["testicules"], dtype=float)
    R = np.asarray(piece.infos["rotation"], dtype=float)
    demi = np.asarray(piece.infos["demi_axes"], dtype=float)
    ancres, pole = _ancres(sc, piece.infos)
    if np.sign(C0[0, 0]) != np.sign(ancres[0, 0]):
        ancres = ancres[::-1]
    # ------------------------------------------------ obstacle : verge, pubis, cuisses
    corps = rv.piece
    marge = (0.5 * h + 0.02) * F.rampe(dist, 0.35, 1.2)
    marge[n_peau0:] = 0.0
    # testicules d'abord sortis de l'obstacle (l'ancien modèle les laissait déborder dans la base
    # de la verge) ; la longueur des cordons est celle de cette position
    from .coeur import _sphere
    obstacle = Distance(corps.points, corps.tous_triangles())
    U = _sphere(96) * demi
    marge_corps = h + 0.05
    C0 = C0.copy()
    for _ in range(80):
        pire = 0.0
        for j in range(2):
            d_, n_ = obstacle.distance(C0[j] + U @ R.T, portee=3.0)
            pen = marge_corps - d_
            dedans = pen > 0
            if dedans.any():
                C0[j] += 0.6 * (n_[dedans] * pen[dedans, None]).mean(axis=0)
                pire = max(pire, float(pen.max()))
        if pire < 0.01:
            break
    l_cordon = np.linalg.norm(C0 + pole - ancres, axis=1) + 0.1

    partie = Partie(
        X=X, w=w, g_rel=g_rel, repos=X0,
        raides=(a[raide], b[raide], l0[raide], comp),
        ressorts=(a[~raide], b[~raide], l0[~raide], k_t[~raide], k_c[~raide]),
        marge=marge, frottement=0.5,
        # deux nappes de peau restent écartées de l'épaisseur de la peau (rayon = demi-épaisseur) ;
        # les voisines sur la peau (moins de 2,5 épaisseurs au repos) ne comptent pas
        rayon_soi=0.5 * h, ecart_soi=max(2.5 * h, 2.6 * pas),
        pression=dict(triangles=tri, origine=X0[G[0]].mean(axis=0), gamma=POIDS_CONTENU * (0.4 + sc.plenitude),
                      part_volume=VOLUME + 0.3 * sc.plenitude, poids=F.rampe(dist, COL_DEBUT, COL_FIN),
                      depart=X),
        corps=dict(centres=C0, rotations=np.repeat(R[None], 2, axis=0), demi_axes=np.repeat(demi[None], 2, axis=0),
                   masses=[MASSE_TESTICULE] * 2, ancres=ancres, poles=np.repeat(pole[None], 2, axis=0),
                   longueurs_cordon=l_cordon, septum=0.42 * sc.testicule_diametre + 0.08,
                   rayon_cordon=RAYON_CORDON, marge_obstacle=marge_corps, cordon_actif=F.rampe(dist, 1.2, 2.5)))
    n_ressorts = len(a)

    def fin(Xs, C, coeur, fait, vmax):
        """Xs : positions de la partie (indices locaux)."""
        X = Xs[:n_peau].copy()
        # calotte du pôle : les anneaux resserrés (ressorts à saut) sont lissés, le pôle au milieu
        cal = np.nonzero(saut > 1)[0]
        if len(cal):
            r0 = max(int(cal.min()), ANNEAUX_FIXES + 1)
            for _ in range(12):
                g_ = X[G[r0 - 1:]]
                moy = 0.25 * (np.roll(g_[1:-1], 1, axis=1) + np.roll(g_[1:-1], -1, axis=1) + g_[:-2] + g_[2:])
                X[G[r0:-1]] = 0.5 * X[G[r0:-1]] + 0.5 * moy
                X[i_pole] = X[G[-1]].mean(axis=0) + (X[G[-1]].mean(axis=0) - X[G[-2]].mean(axis=0)) * 0.6
                X[G[-1]] = 0.5 * X[G[-1]] + 0.25 * (X[G[-2]] + X[i_pole])
        resume = {"volume": coeur.pression["dernier"], "volume_cible": coeur.pression["cible"],
                  "p0": coeur.pression["p0"], "pas": fait, "vitesse": vmax, "particules": n,
                  "ressorts": n_ressorts, "appareil": coeur.dev}
        return X, C, resume
    return partie, fin
