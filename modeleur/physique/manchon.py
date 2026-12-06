"""Manchon de peau de la verge (peau de la tige + prépuce) sur le cœur physique unifié.

Même description que le prototype (prepuce_physique.py : longueurs de repos, adhérence, bases
fixes), mais résolue par coeur.py dans l'espace réel :

* **contact** avec la vraie surface du corps (distance signée au maillage, gland et sillon
  compris), au lieu d'un champ de hauteur autour de l'axe redressé ;
* **contact de la peau avec elle-même** (sphères) : les deux feuillets du prépuce, les plis ;
* **courbe en J** : ressort souple jusqu'au pied de la courbe, puis presque inextensible
  (contrainte rigide en Gauss-Seidel) ;
* **pesanteur** de la posture.

Le résultat est ramené dans le repère redressé de l'axe pour le maillage.
"""
from __future__ import annotations

import numpy as np

from ..geometrie import fonctions as F

MASSE_INERTE = 0.02          # g par particule (convergence ; sans effet sur l'équilibre)
RAYON_SOI_MIN = 0.035        # cm : contact de la peau avec elle-même (plis) ; les deux feuillets du
                             # prépuce sont tenus par leur ordre radial (coeur._feuillets)
PAS = 3000                   # pas au plus
PART_FEUILLETS = 1.0         # part de l'écart entre feuillets corrigée à chaque pas
LIEN_MAX = 0.8               # cm : bord du sac relié à la base du manchon s'il en est à moins de ça
RAIDEUR_LIEN = 4.0           # raideur des liens de couture, relative à la membrane du manchon


def vers_monde(axe, X):
    """(…, 3) repère redressé (ρ cos φ, ρ sin φ, a) → monde."""
    rho = np.hypot(X[..., 0], X[..., 1])
    return axe.balayer(X[..., 2], rho, np.arctan2(X[..., 1], X[..., 0]))


def vers_axe(axe, P, a0):
    """Inverse de `vers_monde` : abscisse du pied de la perpendiculaire à l'axe (départ `a0`)."""
    a = np.asarray(a0, dtype=float).copy()
    e = 1e-3
    for _ in range(8):                      # Newton sur f(a) = (P − C(a))·T(a)
        C, T, _, _ = axe.evaluer(a)
        C2, T2, _, _ = axe.evaluer(a + e)
        f = np.einsum("...k,...k->...", P - C, T)
        f2 = np.einsum("...k,...k->...", P - C2, T2)
        d = (f2 - f) / e
        a = a - f / np.where(d < -0.2, d, -0.2)
    C, T, N, B = axe.evaluer(a)
    r = P - C
    # repère de balayer : radial = cos φ · N + sin φ · B (vérifié par l'aller-retour)
    return np.stack([np.einsum("...k,...k->...", r, N), np.einsum("...k,...k->...", r, B), a], axis=-1)


def _verifier_repere(axe):
    """balayer et evaluer partagent-ils le même (N, B) ? Sinon, φ est décalé : on le mesure."""
    a = np.array([0.5 * axe.longueur])
    P = axe.balayer(a, np.array([1.0]), np.array([0.0]))
    C, _, N, B = axe.evaluer(a)
    return float(np.arctan2(np.dot(P[0] - C[0], B[0]), np.dot(P[0] - C[0], N[0])))


def resoudre(X, inv_m, cible, k_colle, aretes, repos, raideur, typ, Q, h, axe, obstacle,
             pesanteur, marge, eps_pied, mou, flexion, cisaillement, frottement,
             pas=None, suivi=None, grille=None, conjoint=None):
    """X (n, 3) repère redressé → X à l'équilibre (repère redressé).

    `conjoint` : dict {"parties": [Partie…], "obstacle": (points, triangles), "pas": int,
    "couture": (indices locaux du bord du sac, 1/masse à leur donner) ou None} : ces parties
    (le sac) sont résolues dans le même cœur que le manchon ; leurs positions finales sont
    rangées dans conjoint["resultat"] = (positions par partie, centres des corps, cœur, pas, vitesse)."""
    from dataclasses import replace

    from scipy.spatial import cKDTree

    from .coeur import Partie, assembler
    decal = _verifier_repere(axe)
    Xw = vers_monde(axe, X)
    Cw = vers_monde(axe, cible)
    n = len(X)
    libre = inv_m > 0
    # masses : inertes (convergence) ; la pesanteur garde le poids réel de chaque particule
    m_reelle = np.where(libre, 1.0 / np.maximum(inv_m, 1e-30), 0.0)
    w = np.where(libre, 1.0 / MASSE_INERTE, 0.0)
    g_rel = m_reelle / MASSE_INERTE
    # ancres de l'adhérence : particules fixes, reliées par des ressorts de longueur nulle
    colle = np.nonzero(libre & (k_colle > 0))[0]
    P = np.concatenate([Xw, Cw[colle]])
    w = np.concatenate([w, np.zeros(len(colle))])
    g_rel = np.concatenate([g_rel, np.zeros(len(colle))])

    a, b = aretes[:, 0], aretes[:, 1]
    membrane = typ <= 1
    k = np.where(typ == 2, flexion, np.where(typ == 3, cisaillement, 1.0)) * raideur
    k_c = np.where(membrane, mou * raideur, k)
    pas_m = float(np.median(np.linalg.norm(Q[a[typ <= 1]] - Q[b[typ <= 1]], axis=1)))
    rayon = max(0.5 * h, RAYON_SOI_MIN)
    feuillets = None
    if grille is not None:                     # ordre des deux feuillets, colonne par colonne
        nt, nphi = grille
        s_ax = np.arange(axe.s[0], axe.s[-1] + 6.0, 0.05)
        C, T, _, _ = axe.evaluer(s_ax)
        exclus = int(max(2, np.ceil(1.5 * h / max(pas_m, 1e-3))))
        feuillets = dict(stations=C, tangentes=T, s0=s_ax[0], ds=0.05, abscisses=X[:, 2], nt=nt, nphi=nphi,
                         ecart=h, exclus=exclus, part=PART_FEUILLETS)
    ancres = n + np.arange(len(colle))
    ressorts = [np.concatenate([a, colle]), np.concatenate([b, ancres]),
                np.concatenate([repos, np.zeros(len(colle))]), np.concatenate([k, k_colle[colle]]),
                np.concatenate([k_c, np.zeros(len(colle))])]
    autres = list(conjoint["parties"]) if conjoint else []
    if conjoint and conjoint.get("couture") is not None and autres:
        # couture : le bord du sac (indices locaux de la première autre partie) est accroché à la
        # base du manchon la plus proche ; les deux bords sont libérés, la peau est d'un seul tenant
        bord, w_bord = conjoint["couture"]
        sac = autres[0]
        # trois premières rangées, dans les colonnes où le manchon part au-dessus de la couture
        nphi_ = grille[1]
        a_col = X[:nphi_, 2]
        haute = np.nonzero(a_col > a_col.min() + 0.5)[0]
        base = (np.arange(3)[:, None] * nphi_ + haute[None, :]).ravel()
        d_, j_ = cKDTree(Xw[base]).query(sac.X[bord])
        ok = d_ < LIEN_MAX
        bord, j_ = np.asarray(bord)[ok], base[j_[ok]]
        if len(bord):
            o_sac = n + len(colle)
            w[j_] = np.where(w[j_] == 0.0, 1.0 / MASSE_INERTE, w[j_])
            w_sac = sac.w.copy()
            w_sac[bord] = np.where(w_sac[bord] == 0.0, w_bord, w_sac[bord])
            autres[0] = replace(sac, w=w_sac)
            # plusieurs points du bord du sac vont souvent au même point du manchon : la raideur est
            # partagée entre eux (sinon ce point est tiré par une touffe de liens et la peau pince)
            nb = np.bincount(j_, minlength=n)[j_]
            k_l = RAIDEUR_LIEN * float(np.median(raideur)) / nb
            ressorts = [np.concatenate([ressorts[0], j_]), np.concatenate([ressorts[1], o_sac + bord]),
                        np.concatenate([ressorts[2], d_[ok]]), np.concatenate([ressorts[3], k_l]),
                        np.concatenate([ressorts[4], k_l])]
            conjoint["liens"] = len(bord)
    partie = Partie(
        X=P, w=w, g_rel=g_rel,
        # distances au repos dans l'espace matériel (peau dépliée) : voisines exclues du contact
        repos=np.concatenate([Q, Q[colle]]),
        # courbe en J : souple de l0 à l0·(1 + ε_pied), raide au-delà (ε_pied : nombre ou par arête)
        raides=(a[membrane], b[membrane], (repos * (1.0 + np.broadcast_to(eps_pied, repos.shape)))[membrane],
                np.zeros(int(membrane.sum()))),
        ressorts=None,
        marge=np.concatenate([np.where(libre, marge, 0.0), np.zeros(len(colle))]), frottement=frottement,
        rayon_soi=np.concatenate([np.full(n, rayon), np.zeros(len(colle))]),
        ecart_soi=max(3.0 * rayon, 2.6 * pas_m), fixes_soi=False, feuillets=feuillets)
    if obstacle is not None and not hasattr(obstacle, "points"):
        obst = obstacle
    elif obstacle is not None:
        obst = (obstacle.points, obstacle.tous_triangles())
    else:
        obst = None
    coeur, deb = assembler([partie] + autres, pesanteur, obstacle=conjoint["obstacle"] if conjoint else obst,
                           passes_raides=6 if autres else 4)
    # ressorts du manchon (et liens) ajoutés aux ressorts des autres parties (indices globaux)
    r_aut = [(q.ressorts, o) for q, o in zip(autres, deb[1:-1]) if q.ressorts is not None]
    tous = [np.concatenate([ressorts[c]] + [np.asarray(r[c]) + (o if c < 2 else 0) for r, o in r_aut])
            for c in range(5)]
    coeur.definir_ressorts(*tous)
    pas_total = int(pas or (max(PAS, conjoint["pas"]) if conjoint else PAS))
    Xw, Cc, fait, vmax = coeur.resoudre(pas=pas_total, dt=1.0 / 600.0, amorti=0.985 if autres else 0.98,
                                        seuil=0.3, pas_max=0.02, suivi=suivi)
    if conjoint:
        # vitesse résiduelle propre à chaque partie (le pli du manchon s'agite plus que le sac)
        v = np.linalg.norm(coeur.v.numpy(), axis=1)
        conjoint["resultat"] = ([Xw[o:f] for o, f in zip(deb[1:-1], deb[2:])], Cc, coeur, fait,
                                [float(v[o:f].max()) for o, f in zip(deb[1:-1], deb[2:])])
    X2 = vers_axe(axe, Xw[:n], X[:, 2])
    if abs(decal) > 1e-6:
        c, s = np.cos(-decal), np.sin(-decal)
        X2[:, 0], X2[:, 1] = c * X2[:, 0] - s * X2[:, 1], s * X2[:, 0] + c * X2[:, 1]
    return X2, {"pas": fait, "vitesse": vmax, "particules": n}
