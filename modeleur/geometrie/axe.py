"""Axe central (ligne médiane) de la verge et repère mobile le long de cet axe.

Construction
------------
La tangente unitaire est décrite par deux angles fonctions de l'abscisse curviligne s :
    tangage p(s)  (élévation au-dessus de l'horizontale),
    lacet   y(s)  (déviation latérale),
    T(s) = (cos p · sin y,  sin p,  cos p · cos y).

p(s) = α · ψ(s / s_α) + Φ(s)        et   y(s) = β · ψ(s / s_α) + Θ_lat · G_lat(s), où
    ψ        est la transition C∞ (élévation à la racine, sur la longueur s_α),
    Φ(s)     la flexion sagittale du schéma : interpolation monotone d'Hermite (PCHIP)
             des angles cumulés aux trois plans de référence,
                 Φ(a_p) = 0,  Φ(a_p + L_p) = θ_p,  Φ(a_p + L_p + L_i) = θ_p + θ_d,
             avec une pente nulle aux plans proximal et pré-coronal. L'angle entre deux plans
             successifs (normales = tangentes de l'axe) vaut donc exactement θ_p puis θ_d ;
             la courbure locale κ = Φ' est continue, sans dépassement, nulle aux deux plans
             extrêmes et répartie entre eux (« angles de flexion » ≠ « courbure locale ») ;
    G_lat(s) la fonction de répartition (cumulée, normalisée) d'une densité gaussienne
             centrée sur la position de la courbure latérale : la courbure est douce et son
             intégrale vaut exactement l'angle demandé.

La ligne médiane est C(s) = ∫₀ˢ T(u) du (intégration par trapèzes sur une grille fine).

Repère à rotation minimale (RMF)
--------------------------------
Pour balayer des sections non circulaires sans vrillage parasite, on utilise le repère
de Bishop (« rotation minimizing frame »). Avec la paramétrisation par angles, il admet
une expression fermée : en notant
    e_p = ∂T/∂p = (−sin p sin y, cos p, −sin p cos y),
    e_y = (∂T/∂y) / cos p = (cos y, 0, −sin y),
la normale N = cos θ · e_p + sin θ · e_y vérifie N' ∥ T si et seulement si
    θ'(s) = y'(s) · sin p(s).
On intègre donc θ, puis B = T × N. Ce calcul est exact, vectorisé et sans dérive
(la méthode itérative de double réflexion de Wang et al. 2008 sert de référence dans les
tests). À s = 0 : T = +z, N = +y (dorsal), B = −x.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .fonctions import gaussienne, rampe
from ..i18n import tr


@dataclass
class Axe:
    s: np.ndarray        # (n,) abscisses curvilignes
    tangage: np.ndarray  # (n,) p(s) en radians
    lacet: np.ndarray    # (n,) y(s)
    roulis: np.ndarray   # (n,) θ(s), angle du repère de Bishop
    torsion: np.ndarray  # (n,) τ(s), rotation volontaire des sections
    points: np.ndarray   # (n, 3) C(s)
    longueur: float      # longueur anatomique L (la grille peut aller au-delà)

    def __post_init__(self):
        self._tangentes = tangente(self.tangage, self.lacet)

    # ----------------------------------------------------------------- évaluations
    def evaluer(self, a):
        """Point, tangente, normale et binormale (avec torsion) aux abscisses `a`.

        Renvoie C, T, N, B de forme a.shape + (3,). Interpolation d'Hermite cubique pour
        les positions (ordre 4) et recalcul exact du repère à partir des angles
        interpolés, donc toujours orthonormé.
        """
        a = np.asarray(a, dtype=float)
        s = self.s
        ac = np.clip(a, s[0], s[-1])
        # grille uniforme : indice et fraction directs, sans recherche dichotomique
        h = s[1] - s[0]
        x = (ac - s[0]) / h
        i = np.clip(x.astype(np.int64), 0, len(s) - 2)
        fr = x - i

        def lerp(v):
            return v[i] + (v[i + 1] - v[i]) * fr

        T, N, B = repere(lerp(self.tangage), lerp(self.lacet), lerp(self.roulis), lerp(self.torsion))

        # Hermite cubique sur la grille (dérivée = tangente)
        u = fr[..., None]
        T0, T1 = self._tangentes[i], self._tangentes[i + 1]
        u2, u3 = u * u, u * u * u
        h00, h10 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u
        h01, h11 = -2 * u3 + 3 * u2, u3 - u2
        C = h00 * self.points[i] + (h10 * h) * T0 + h01 * self.points[i + 1] + (h11 * h) * T1
        # au-delà de la grille : prolongement rectiligne
        depasse = (a - ac)[..., None]
        C = C + depasse * T
        return C, T, N, B

    def balayer(self, a, rho, phi):
        """Positions X = C(a) + ρ · (cos φ · N(a) + sin φ · B(a)) pour des tableaux a, ρ, φ.

        Version optimisée de `evaluer` pour le balayage de toute la grille : avec
        ψ = φ − θ − τ, la direction radiale vaut cos ψ · e_p − sin ψ · e_y, ce qui évite
        de construire N et B explicitement. Pour a ≤ 0 (socle), le prolongement
        rectiligne de l'axe donne exactement le repère de la paroi.
        """
        s = self.s
        a = np.asarray(a, dtype=float)
        ac = np.clip(a, s[0], s[-1])
        h = s[1] - s[0]
        x = (ac - s[0]) / h
        i = np.clip(x.astype(np.int64), 0, len(s) - 2)
        u = x - i
        i1 = i + 1

        def lerp(v):
            return v[i] + (v[i1] - v[i]) * u

        p, y = lerp(self.tangage), lerp(self.lacet)
        psi = phi - lerp(self.roulis) - lerp(self.torsion)
        sp, cp, sy, cy = np.sin(p), np.cos(p), np.sin(y), np.cos(y)
        cps, sps = np.cos(psi), np.sin(psi)
        T = (cp * sy, sp, cp * cy)
        radial = (-cps * sp * sy - sps * cy, cps * cp, -cps * sp * cy + sps * sy)
        u2 = u * u
        u3 = u2 * u
        h00, h10 = 2 * u3 - 3 * u2 + 1, (u3 - 2 * u2 + u) * h
        h01, h11 = -2 * u3 + 3 * u2, (u3 - u2) * h
        depasse = a - ac
        X = np.empty(a.shape + (3,))
        for k in range(3):
            Pk, Tk = self.points[:, k], self._tangentes[:, k]
            C = h00 * Pk[i] + h10 * Tk[i] + h01 * Pk[i1] + h11 * Tk[i1]
            X[..., k] = C + depasse * T[k] + rho * radial[k]
        return X

    def courbure(self, a=None):
        """Courbure κ = sqrt(p'² + cos²p · y'²) (en cm⁻¹), sur la grille ou aux abscisses a."""
        dp = np.gradient(self.tangage, self.s)
        dy = np.gradient(self.lacet, self.s)
        k = np.sqrt(dp**2 + (np.cos(self.tangage) * dy) ** 2)
        return k if a is None else np.interp(a, self.s, k)


# --------------------------------------------------------------------------- repères
def tangente(p, y):
    cp = np.cos(p)
    return np.stack([cp * np.sin(y), np.sin(p), cp * np.cos(y)], axis=-1)


def repere(p, y, theta, tau=0.0):
    """Repère (T, N, B) à partir des angles ; la torsion τ fait tourner N et B autour de T."""
    sp, cp, sy, cy = np.sin(p), np.cos(p), np.sin(y), np.cos(y)
    T = np.stack([cp * sy, sp, cp * cy], axis=-1)
    ep = np.stack([-sp * sy, cp, -sp * cy], axis=-1)
    ey = np.stack([cy, np.zeros_like(cy), -sy], axis=-1)
    ang = (np.asarray(theta) + tau)[..., None]
    N = np.cos(ang) * ep + np.sin(ang) * ey
    B = np.cross(T, N)
    return T, N, B


# --------------------------------------------------------------------------- construction
def repartition(s, L, position, etendue):
    """Fonction de répartition G(s) d'une densité de courbure lisse sur [0, L].

    Densité = gaussienne(centre = position·L, σ = étendue·L/2) × fenêtre nulle aux deux
    extrémités (la courbure s'annule à la base et à la pointe, ce qui garde la base
    perpendiculaire à la paroi). G(0) = 0, G(L) = 1, G = 1 au-delà de L.
    """
    sig = max(etendue * L * 0.5, 1e-3)
    g = gaussienne(s - position * L, sig)
    g = g * rampe(s, 0.0, min(1.0, 0.15 * L)) * (1.0 - rampe(s, L - min(0.6, 0.1 * L), L))
    G = cumulative_trapezoid(g, s, initial=0.0)
    total = np.interp(L, s, G)
    if total <= 1e-12:
        return np.zeros_like(s)
    return np.clip(G / total, 0.0, 1.0)


def flexion_sagittale(s, a_p, L_p, L_i, theta_p, theta_d):
    """Angle cumulé Φ(s) (radians) de la flexion sagittale entre les plans de référence.

    Interpolation PCHIP par les angles cumulés aux plans ; deux nœuds fictifs de même
    valeur, avant le plan proximal et après le plan pré-coronal, imposent une pente
    (donc une courbure) nulle sur ces deux plans. Φ est constante hors de [a_p, a_d].
    """
    from scipy.interpolate import PchipInterpolator
    a_i, a_d = a_p + L_p, a_p + L_p + L_i
    tp, td = np.radians(theta_p), np.radians(theta_d)
    x = np.array([a_p - L_p, a_p, a_i, a_d, a_d + L_i])
    y = np.array([0.0, 0.0, tp, tp + td, tp + td])
    phi = PchipInterpolator(x, y)(np.clip(s, a_p, a_d))
    return np.where(s <= a_p, 0.0, np.where(s >= a_d, tp + td, phi))


def construire_axe(posture, longueur, s_max, rayon_base, n=4096, flexion=None, tangage=None, lacet=None):
    """Construit l'axe et renvoie (axe, remarques).

    `rayon_base` sert à allonger le redressement s'il serait plus serré que le rayon
    de la verge (sinon la surface s'auto-intersecterait côté concave).
    `flexion` = (a_p, L_p, L_i, θ_p, θ_d) : plans de référence et angles de flexion
    sagittale du schéma (degrés) ; None = pas de flexion.
    `tangage` = (s, p) : profil de tangage imposé (radians), par exemple l'équilibre de la tige
    sous son poids (erection.py) ; il remplace élévation et flexions.
    """
    remarques = []
    L = float(longueur)
    s = np.linspace(0.0, float(max(s_max, L)), n)

    alpha = np.radians(posture.elevation)
    beta = np.radians(posture.azimut)
    s_alpha = posture.raccord_elevation
    # courbure maximale du redressement ≈ 2·|angle| / s_alpha (pente max de ψ = 2)
    angle_redressement = np.hypot(alpha, beta)
    s_min = 2.0 * angle_redressement * rayon_base / 0.8
    if s_alpha < s_min:
        remarques.append(tr("Longueur de redressement portée à {s:.1f} cm pour éviter une auto-intersection.", s=s_min))
        s_alpha = s_min
    s_alpha = min(s_alpha, 0.8 * L)

    r = rampe(s, 0.0, s_alpha)
    if tangage is not None:
        from scipy.interpolate import PchipInterpolator
        ts, tp = tangage
        p = PchipInterpolator(ts, tp)(np.clip(s, ts[0], ts[-1]))
    else:
        p = alpha * r
        if flexion is not None:
            p = p + flexion_sagittale(s, *flexion)
    y = beta * r + np.radians(posture.courbure_laterale) * repartition(
        s, L, posture.position_courbure_laterale, posture.etendue_courbure_laterale)
    if lacet is not None:                # écart latéral de la tige à l'équilibre (physique/tige.py)
        y = y + np.interp(s, lacet[0], lacet[1])
    p = np.clip(p, -np.radians(175), np.radians(175))

    dy = np.gradient(y, s)
    theta = cumulative_trapezoid(dy * np.sin(p), s, initial=0.0)
    tau = np.radians(posture.torsion) * rampe(s, 0.0, L)

    T = tangente(p, y)
    points = np.stack([cumulative_trapezoid(T[:, k], s, initial=0.0) for k in range(3)], axis=-1)
    return Axe(s, p, y, theta, tau, points, L), remarques
