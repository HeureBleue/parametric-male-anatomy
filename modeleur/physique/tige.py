"""Tige : poutre en trois dimensions, à l'équilibre sous une pesanteur quelconque et contre
de vrais obstacles (peau du sac simulé, pubis, cuisses).

Même modèle que erection.py (poutre discrète, raideur de flexion EI/h par articulation,
courbure limitée par le rayon de la section), étendu au lacet : chaque segment a un tangage θ
et un lacet ψ ; sa tangente est (cos θ sin ψ, sin θ, cos θ cos ψ), comme l'axe (axe.py).

    E = Σ ½ c_j [(u_j − u*_j)² + q_j²]  −  Σ m_i g·x_i  +  ½ k Σ pén_i²  + limite de courbure

u_j = θ_j − θ_{j−1}, q_j = ψ_j − ψ_{j−1} ; x_i : milieu du segment i. La pénétration est celle
de la section (ellipse : demi-largeur a, épaisseur ventrale b) dans l'obstacle, mesurée le long
de la normale de l'obstacle : rayon d'appui r(n) = √(a² n_x² + b² n_⊥²). Unités SI (m, kg, s).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


RACINE_LATERALE = 40.0     # raideur de la racine en lacet / en tangage


class Contact:
    """Obstacles de la tige : peau du sac (nuage de sommets et normales, plan tangent du sommet
    le plus proche) et paroi pubienne (champ de hauteur z_p(x, y)). Longueurs en cm."""

    def __init__(self, sac=None, paroi=None):
        """`sac` : objet à méthode distance(X) → (d, normale) (coeur.Distance sur la poche fermée)."""
        self.sac = sac
        self.paroi = paroi if (paroi is not None and paroi.presente) else None

    def distance(self, X):
        """Distance signée (cm, positive dehors) au plus proche obstacle et sa normale sortante."""
        n = len(X)
        d = np.full(n, 1e3)
        nrm = np.tile([0.0, 0.0, 1.0], (n, 1))
        if self.sac is not None:
            d, nrm = self.sac.distance(X)
        if self.paroi is not None:
            zp, dzx, dzy = self.paroi.z(X[:, 0], X[:, 1], derivee=True)
            norme = np.sqrt(1.0 + dzx**2 + dzy**2)
            dp = (X[:, 2] - zp) / norme
            npar = np.column_stack([-dzx, -dzy, np.ones(n)]) / norme[:, None]
            plus = dp < d
            d = np.where(plus, dp, d)
            nrm = np.where(plus[:, None], npar, nrm)
        return d, nrm


def equilibre(h, m, c, u_repos, hk, a, b, g, contact, soude, u0=None, q0=None):
    """Incréments de tangage u et de lacet q (rad) à l'équilibre.

    h, m : longueur (m) et masse (kg) des segments ; c : raideurs des articulations (N·m/rad) ;
    hk : incrément d'angle maximal par articulation ; a, b : demi-largeur et épaisseur ventrale
    des sections (m) ; g : pesanteur (m/s², repère du modèle) ; contact : `Contact` ;
    soude : poids du contact par segment (0 près de la racine, où la peau du sac est soudée).
    """
    n = len(h)
    g = np.asarray(g, dtype=float)
    # en lacet, la racine est tenue par les ligaments suspenseur et fundiforme et par la peau du
    # pubis : bien plus raide qu'en tangage, où elle pivote
    cq = c.copy()
    cq[0] *= RACINE_LATERALE
    c_pen = 50.0 * c.max()
    k_contact = 20.0 * float(np.linalg.norm(g)) * float(np.sum(m)) * float(np.sum(h))   # pén. en cm
    echelle = 1.0 / max(float(np.sum(c)) * 1e-3, 1e-12)

    def positions(th, ps):
        ct = np.cos(th)
        T = np.column_stack([ct * np.sin(ps), np.sin(th), ct * np.cos(ps)])
        fin = np.cumsum(T * h[:, None], axis=0)
        return fin - 0.5 * T * h[:, None], T

    def f(v):
        u, q = v[:n], v[n:]
        th, ps = np.cumsum(u), np.cumsum(q)
        X, T = positions(th, ps)
        E = 0.5 * np.sum(c * (u - u_repos) ** 2 + cq * q**2)
        gu = c * (u - u_repos)
        gq = cq * q
        for w_ in (u, q):                                   # limite de courbure
            exc = np.maximum(np.abs(w_) - hk, 0.0)
            E += 0.5 * c_pen * np.sum(exc**2)
            if w_ is u:
                gu = gu + c_pen * exc * np.sign(w_)
            else:
                gq = gq + c_pen * exc * np.sign(w_)
        # forces extérieures F_i = −∂E/∂x_i
        E -= float(np.sum(m[:, None] * X * g))
        Fx = m[:, None] * g
        if contact is not None:
            d, nrm = contact.distance(100.0 * X)
            n_ax = np.einsum("ij,ij->i", nrm, T)
            n_perp = np.sqrt(np.clip(1.0 - nrm[:, 0] ** 2 - n_ax**2, 0.0, 1.0))
            r = np.sqrt((a * nrm[:, 0]) ** 2 + (b * n_perp) ** 2)
            pen = np.maximum(100.0 * r - d, 0.0) * soude     # cm
            E += 0.5 * k_contact * float(np.sum(pen**2))
            Fx = Fx + (k_contact * pen * soude * 100.0)[:, None] * nrm
        # report sur les angles : x_i dépend de θ_j, ψ_j pour j ≤ i (moitié pour j = i)
        S = np.cumsum(Fx[::-1], axis=0)[::-1] - 0.5 * Fx
        ct, st = np.cos(th), np.sin(th)
        sp, cps = np.sin(ps), np.cos(ps)
        dT_th = np.column_stack([-st * sp, ct, -st * cps])
        dT_ps = np.column_stack([ct * cps, np.zeros(n), -ct * sp])
        g_th = -h * np.einsum("ij,ij->i", S, dT_th)
        g_ps = -h * np.einsum("ij,ij->i", S, dT_ps)
        gu = gu + np.cumsum(g_th[::-1])[::-1]
        gq = gq + np.cumsum(g_ps[::-1])[::-1]
        return E * echelle, np.concatenate([gu, gq]) * echelle

    v0 = np.concatenate([u_repos.copy() if u0 is None else u0, np.zeros(n) if q0 is None else q0])
    res = minimize(f, v0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, ftol=1e-13, gtol=1e-9))
    return res.x[:n], res.x[n:]
