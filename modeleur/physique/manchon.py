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
             pas=None, suivi=None, grille=None):
    """X (n, 3) repère redressé → X à l'équilibre (repère redressé)."""
    from .coeur import Coeur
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
    coeur = Coeur(P, w, g_rel, pesanteur=pesanteur)
    # distances au repos dans l'espace matériel (peau dépliée) : voisines exclues du contact
    repos_m = np.concatenate([Q, Q[colle]])
    coeur.repos.assign(np.ascontiguousarray(repos_m, dtype=np.float32))

    a, b = aretes[:, 0], aretes[:, 1]
    membrane = typ <= 1
    # courbe en J : souple de l0 à l0·(1 + ε_pied), raide au-delà
    coeur.definir_ressorts_raides(a[membrane], b[membrane], repos[membrane] * (1.0 + eps_pied),
                                  compression=0.0, passes=4)
    k = np.where(typ == 2, flexion, np.where(typ == 3, cisaillement, 1.0)) * raideur
    k_c = np.where(membrane, mou * raideur, k)
    ia = np.concatenate([a, colle])
    ib = np.concatenate([b, n + np.arange(len(colle))])
    coeur.definir_ressorts(ia, ib, np.concatenate([repos, np.zeros(len(colle))]),
                           np.concatenate([k, k_colle[colle]]), np.concatenate([k_c, np.zeros(len(colle))]))
    if obstacle is not None:
        mg = np.concatenate([np.where(libre, marge, 0.0), np.zeros(len(colle))])
        coeur.definir_obstacle(obstacle.points, obstacle.tous_triangles(), mg, frottement=frottement)
    pas_m = float(np.median(np.linalg.norm(Q[a[typ <= 1]] - Q[b[typ <= 1]], axis=1)))
    rayon = max(0.5 * h, RAYON_SOI_MIN)
    coeur.definir_contact_soi(rayon=rayon, ecart_repos=max(3.0 * rayon, 2.6 * pas_m), periode=4,
                             fixes=False)
    if grille is not None:                     # ordre des deux feuillets, colonne par colonne
        nt, nphi = grille
        s_ax = np.arange(axe.s[0], axe.s[-1] + 6.0, 0.05)
        C, T, _, _ = axe.evaluer(s_ax)
        exclus = int(max(2, np.ceil(1.5 * h / max(pas_m, 1e-3))))
        coeur.definir_feuillets(C, T, s_ax[0], 0.05, X[:, 2], nt, nphi, h, exclus)
    Xw, _, fait, vmax = coeur.resoudre(pas=int(pas or PAS), dt=1.0 / 600.0, amorti=0.98, seuil=0.3,
                                       pas_max=0.02, suivi=suivi)
    X2 = vers_axe(axe, Xw[:n], X[:, 2])
    if abs(decal) > 1e-6:
        c, s = np.cos(-decal), np.sin(-decal)
        X2[:, 0], X2[:, 1] = c * X2[:, 0] - s * X2[:, 1], s * X2[:, 0] + c * X2[:, 1]
    return X2, {"pas": fait, "vitesse": vmax, "particules": n}
