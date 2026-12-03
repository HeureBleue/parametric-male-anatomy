"""Surface de la verge : socle pubien, tige, couronne, gland, prépuce, détails.

Principe : surface de révolution généralisée, balayée le long d'un axe courbe
------------------------------------------------------------------------------
La surface entière est UNE seule nappe paramétrée X(t, φ) :

    X(t, φ) = C(a) + ρ · (cos(φ + τ(a)) · N(a) + sin(φ + τ(a)) · B(a))

* (C, N, B) : axe central et repère à rotation minimale (voir axe.py), τ la torsion ;
* pour chaque angle φ, le couple (a(t), ρ(t)) décrit un MÉRIDIEN : une courbe plane
  (abscisse axiale, distance à l'axe) qui part du centre du dos du socle, en fait le
  tour, longe la paroi pubienne, passe le congé de raccord, suit la tige et le gland
  et se referme sur l'axe à la pointe.

Chaque méridien est d'abord calculé finement (≈ 1500 points) comme une fonction
ρ(a, φ) composée de briques analytiques, puis ré-échantillonné à nt points par une abscisse curviligne
pondérée qui densifie les zones courbées (couronne, pointe, raccords). Comme chaque
méridien est une fonction de a, la nappe ne peut pas se replier sur elle-même ; seule
une courbure d'axe plus forte que 1/ρ peut provoquer une auto-intersection, ce que le
moteur détecte et signale.

Les deux extrémités du méridien sont sur l'axe (ρ = 0) avec une tangente perpendiculaire
à l'axe : la nappe se ferme en deux pôles sans pointe. Le maillage obtenu est fermé
(étanche) et orienté.

Géométrie de base d'après le schéma de paramétrisation
------------------------------------------------------
* Trois plans de référence perpendiculaires à l'axe longitudinal : proximal (a = a_p),
  intermédiaire (a_p + L_p), pré-coronal (a_p + L_p + L_i) ; la couronne est à L_c plus loin.
* Dans chaque plan, la coupe transversale (schéma C) est un ovale exact : épaisseur dorsale
  h_d et ventrale h_v mesurées depuis l'axe (entre les corps caverneux), largeur w au niveau
  de l'axe. Entre les plans, h_d, h_v et w suivent des splines cubiques naturelles (C²).
* Le corps spongieux (centre à δ_s côté ventral, rayon R_s) façonne la ligne médiane
  ventrale ; h_v = δ_s + R_s quand il est tangent au contour.
* Gland (schéma A) : dans chaque plan méridien, le profil est l'enveloppe extérieure du
  cercle coronal (rayon R_c) et de la sphère apicale (rayon R_a, centrée sur l'axe) : arc
  coronal, segment tangent commun, arc apical jusqu'à la pointe.
* Les flexions sagittales θ_p et θ_d sont portées par l'axe (voir axe.py).

Régions (attribut « region » par sommet) : voir REGIONS.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

from . import fonctions as F
from . import veines as V
from ..i18n import tr
from .axe import construire_axe
from .maillage import Piece, normales_sommets, topologie_grille

REGIONS = {
    0: "Socle pubien", 1: "Raccord", 2: "Tige", 3: "Sillon", 4: "Couronne",
    5: "Gland", 6: "Méat", 7: "Prépuce", 8: "Scrotum",
}
SOCLE, RACCORD, TIGE, SILLON, COURONNE, GLAND, MEAT, PREPUCE, SCROTUM = range(9)

# Poids de densité du maillage par région (plus grand = plus de sections)
POIDS_REGION = np.array([0.55, 1.0, 1.0, 1.5, 2.0, 1.7, 2.0, 1.3, 1.0])
LONGUEUR_COUDE = 0.25   # cm de « longueur virtuelle » ajoutée par radian de courbure du méridien


@dataclass
class ResultatVerge:
    piece: Piece
    axe: object
    mesures: dict = field(default_factory=dict)
    remarques: list = field(default_factory=list)
    infos: dict = field(default_factory=dict)   # grandeurs utiles au scrotum, à l'affichage


# =========================================================================== sections
def section_ovale(phi, h_d, h_v, demi_largeur, aplatissement):
    """Contour de la coupe transversale (schéma C) : rayon polaire ρ(φ) autour de l'axe.

    Superellipse à demi-axes variables :  |sin φ / a|ⁿ + |cos φ / b(φ)|ⁿ = ρ⁻ⁿ,  avec
        a = w / 2,   b(φ) = h_v + (h_d − h_v) · (1 + cos φ) / 2.
    Donc ρ(0) = h_d (dorsal), ρ(π) = h_v (ventral), ρ(±π/2) = w / 2, exactement ; la
    dérivée de ρ·|sin φ| s'annule en ±π/2, si bien que la plus grande largeur de la section
    est w, au niveau de l'axe. L'exposant n(φ) passe en douceur de 2 (côté ventral) à
    2 + 2·aplatissement (côté dorsal) ; b et n sont C∞ en φ et n ≥ 2 : contour C² partout.
    Les grandeurs peuvent être des tableaux diffusables (φ en lignes, a en colonnes).
    """
    c = np.cos(phi)
    s = np.abs(np.sin(phi))
    b = h_v + (h_d - h_v) * (0.5 + 0.5 * c)
    n = 2.0 + 2.0 * aplatissement * F.rampe(c, -0.1, 0.5)
    u, v = s / demi_largeur, np.abs(c) / b
    if np.ndim(n) < 2 or n.shape[1] != 1 or np.ndim(u) < 2:
        return (u**n + v**n) ** (-1.0 / n)
    # lignes où n = 2 (côté ventral) : carrés et racine, bien plus rapides que les puissances
    u, v = np.broadcast_arrays(u, v)
    out = np.empty(u.shape)
    deux = n[:, 0] == 2.0
    out[deux] = 1.0 / np.sqrt(u[deux] ** 2 + v[deux] ** 2)
    nn = n[~deux]
    out[~deux] = (u[~deux] ** nn + v[~deux] ** nn) ** (-1.0 / nn)
    return out


def demi_ouverture_spongieux(delta_s, R_s):
    """Demi-angle sous lequel le corps spongieux est vu depuis l'axe : arcsin(R_s / δ_s)."""
    return float(np.arcsin(min(R_s / delta_s, 1.0)))


def relief_spongieux(phi, rho, h_v, delta_s, R_s):
    """Relief du corps spongieux sur la ligne médiane ventrale (schéma C).

    Le corps spongieux est le disque de centre (0, −δ_s), de rayon R_s, dans le plan de
    coupe. Près de la ligne médiane ventrale, le contour suit l'arc E concentrique au corps
    spongieux et passant par le point ventral, à la distance h_v de l'axe :
        r_E = h_v − δ_s  (≥ R_s ; r_E = R_s : corps spongieux tangent, h_v = δ_s + R_s),
        E(Δ) = δ_s cos Δ + √(r_E² − δ_s² sin² Δ),   Δ = écart angulaire à la ligne ventrale.
    Raccord : ρ ← ρ + β(Δ) · (E − ρ), avec β = 1 − ψ(Δ / Δ_s), Δ_s = 0,9 · arcsin(R_s / δ_s) :
    poids C∞ à support compact, égal à 1 sur la ligne médiane. h_v reste exact ; R_s règle
    l'étendue angulaire du relief et δ_s sa netteté.
    """
    D = np.abs(F.ecart_angulaire(phi, np.pi))
    beta = 1.0 - F.rampe(D, 0.0, 0.9 * demi_ouverture_spongieux(delta_s, R_s))
    r_E = h_v - delta_s
    E = delta_s * np.cos(D) + np.sqrt(np.maximum(r_E**2 - (delta_s * np.sin(D)) ** 2, 0.0))
    return rho + beta * (E - rho)


def contour_socle(phi, so):
    """Rayon du contour du socle : superellipse (n = 2,5) d'étendues haut / bas différentes."""
    haut = np.where(np.cos(phi) > 0, so.hauteur_haut, so.hauteur_bas)
    return F.rayon_polaire_superellipse(phi, so.demi_largeur, haut, 2.5)


# =========================================================================== profil
BAS = -1.0e3   # valeur « absente » pour les maxima (au lieu de −∞, sans NaN)


class Profil:
    """Profil ρ(a, φ) de la partie « fonction » du méridien (a ≥ 0), d'après le schéma.

    Toutes les grandeurs dépendant de φ ont la forme (nφ, 1) ; a a la forme (1, na).
    """

    def __init__(self, p, phi, a_p):
        ax, ep, la, cp, g = p.axe, p.epaisseurs, p.largeurs, p.coupe, p.gland
        P = phi[:, None]
        self.P, self.p = P, p
        # plans de référence, couronne et pointe (abscisses le long de l'axe)
        self.a_p = a_p
        self.a_i = a_p + ax.longueur_proximale
        self.a_d = self.a_i + ax.longueur_intermediaire
        self.a_c0 = self.a_d + ax.longueur_precoronale        # sommet dorsal de la couronne
        self.Lg = g.longueur
        self.L = self.a_c0 + self.Lg                          # pointe du gland
        self.s_d = self.a_d
        noeuds = [self.a_p, self.a_i, self.a_d]

        def spline(valeurs):
            # cubique d'Hermite monotone par morceaux (PCHIP) : pas de dépassement entre les
            # plans ; un extremum tombe exactement sur son plan (la largeur intermédiaire est
            # bien la largeur maximale au plan intermédiaire, pas plus loin le long de l'axe)
            return PchipInterpolator(noeuds, valeurs)
        self._splines = (
            spline([ep.dorsale_proximale, ep.dorsale_intermediaire, ep.dorsale_distale]),
            spline([ep.ventrale_proximale, ep.ventrale_intermediaire, ep.ventrale_distale]),
            spline([la.proximale, la.intermediaire, la.distale]))
        self.delta_s, self.R_s = cp.decalage_spongieux, cp.rayon_spongieux
        self.aplatissement = cp.aplatissement_dorsal
        self.arrondi = cp.arrondi_section / 100.0

        # couronne : sommet selon φ (oblique, plus distal côté ventral, encoche en V)
        Lg = self.Lg
        obl = min(g.obliquite_couronne, 0.6 * Lg)
        s_oblique = self.a_c0 + obl * (1.0 - np.cos(P)) / 2.0
        encoche = F.bosse_angulaire(P - np.pi, np.radians(g.largeur_encoche))
        s_c = s_oblique + g.encoche_frein * encoche
        self.s_c = np.minimum(s_c, self.L - 0.3 * Lg)
        self.s_oblique = np.minimum(s_oblique, self.L - 0.3 * Lg)   # sans l'encoche en V
        self.s_c_ventral = float(self.s_c[np.argmin(np.abs(phi - np.pi)), 0])

        # cercle coronal : sommet à la saillie au-dessus de la tige, rayon R_c (schéma A-11)
        self.R_c, self.R_a = g.rayon_coronal, g.rayon_apical
        saillie = g.saillie_couronne * (1.0 - 0.8 * (1.0 - self.arrondi) * encoche)
        self.rho_top = self.enveloppe(self.s_c) + saillie          # (nφ, 1)
        self.y1 = self.rho_top - self.R_c
        # sphère apicale : centre sur l'axe, tangente au plan de la pointe (schéma A-12)
        self.x2 = self.L - self.R_a
        # face postérieure de la couronne. Si la saillie est inférieure à R_c, le cercle coronal
        # sort de la tige en a* = s_c − √(2 R_c σ − σ²) (σ = saillie) ; sinon une « jupe » en
        # quart d'ellipse prolonge le cercle, depuis son point le plus reculé, jusqu'au fond
        # du sillon, et a* est l'endroit où cette jupe sort de la tige.
        fond = self.enveloppe(self.s_c - self.R_c) - g.profondeur_sillon
        self.e_r = np.maximum(self.y1 - fond, 0.0) + 0.02
        self.e_a = 0.8 * self.e_r + 0.05
        sig = np.clip(saillie, 0.0, None)
        q = np.clip((sig - self.R_c) / self.e_r, 0.0, 1.0)
        self.a_sortie = np.where(sig < self.R_c,
                                 self.s_c - np.sqrt(np.maximum(2.0 * self.R_c * sig - sig**2, 0.0)),
                                 self.s_c - self.R_c - self.e_a * (1.0 - np.sqrt(1.0 - q**2)))
        self.pied = self.a_sortie - 0.1                      # fond du sillon balano-préputial
        self.w_rim = float(np.mean(self.s_c - self.a_sortie)) + 0.05
        self.w_sul = g.largeur_sillon
        # tangente extérieure commune au cercle coronal et à la sphère apicale, dans chaque
        # plan méridien (a, ρ) : normale n telle que n·(c₂ − c₁) = R_c − R_a, côté ρ > 0
        dx, dy = self.x2 - self.s_c, -self.y1
        d = np.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        ct = np.clip((self.R_c - self.R_a) / d, -1.0, 1.0)
        st = np.sqrt(1.0 - ct**2)
        nx, ny = ct * ux - st * uy, ct * uy + st * ux
        self.t1 = (self.s_c + self.R_c * nx, self.y1 + self.R_c * ny)
        self.t2 = (self.x2 + self.R_a * nx, self.R_a * ny)
        self.tangente = (d > abs(self.R_c - self.R_a) + 1e-6) & (self.t2[0] > self.t1[0] + 1e-6)

    # ---------------------------------------------------------------- tige
    def cotes(self, a):
        """h_d(a), h_v(a), w(a) : interpolation monotone (PCHIP) par les trois plans,
        prolongement affine au-delà (raccord C¹)."""
        ac = np.clip(a, self.a_p, self.a_d)
        return [np.maximum(sp(ac) + sp(ac, 1) * (a - ac), 0.3) for sp in self._splines]

    def enveloppe(self, a):
        """Contour de la coupe à l'abscisse a : ovale (h_d, h_v, w) et corps spongieux."""
        h_d, h_v, w = self.cotes(a)
        h_v = np.maximum(h_v, self.delta_s + self.R_s)      # corps spongieux saillant
        rho = section_ovale(self.P, h_d, h_v, 0.5 * w, self.aplatissement)
        contour = relief_spongieux(self.P, rho, h_v, self.delta_s, self.R_s)
        if self.arrondi:
            cos_phi = np.cos(self.P)
            hauteur = np.where(cos_phi >= 0, h_d, h_v)
            ovale = 1.0 / np.hypot(2.0 * np.sin(self.P) / w, cos_phi / hauteur)
            contour += self.arrondi * (ovale - contour)
        return contour

    # ---------------------------------------------------------------- gland
    def profil_gland(self, a):
        """Profil du gland dans chaque plan méridien.

        Enveloppe extérieure du cercle coronal (centre (s_c, y₁), rayon R_c) et de la sphère
        apicale (centre (L − R_a, 0), rayon R_a) : arc coronal, segment tangent commun, arc
        apical qui se referme perpendiculairement sur l'axe à la pointe. En arrière du point
        le plus reculé du cercle coronal, la face postérieure de la couronne descend vers le
        sillon en quart d'ellipse (tangente verticale au raccord avec le cercle).
        """
        x1, y1, Rc, x2, Ra = self.s_c, self.y1, self.R_c, self.x2, self.R_a
        u1, u2 = a - x1, a - x2
        c1 = np.where(np.abs(u1) <= Rc, y1 + np.sqrt(np.maximum(Rc**2 - u1**2, 0.0)), BAS)
        c2 = np.where(np.abs(u2) <= Ra, np.sqrt(np.maximum(Ra**2 - u2**2, 0.0)), BAS)
        (t1a, t1r), (t2a, t2r) = self.t1, self.t2
        dans = self.tangente & (a >= t1a) & (a <= t2a)
        seg = np.where(dans, t1r + (a - t1a) * (t2r - t1r) / np.maximum(t2a - t1a, 1e-9), BAS)
        v = (x1 - Rc - a) / self.e_a
        jupe = np.where((v >= 0.0) & (v <= 1.0),
                        y1 - self.e_r * np.sqrt(np.clip(v * (2.0 - v), 0.0, 1.0)), BAS)
        profil = np.maximum(np.maximum(c1, c2), np.maximum(seg, jupe))
        if self.p.gland.creux_dorsal:
            t = np.clip((a - t1a) / np.maximum(t2a - t1a, 1e-9), 0.0, 1.0)
            poids = (4.0 * t * (1.0 - t))**2 * np.maximum(np.cos(self.P), 0.0)**2
            profondeur = np.minimum(self.p.gland.creux_dorsal, 0.5 * np.maximum(profil, 0.0))
            profil = profil - np.where(dans, profondeur * poids, 0.0)
        return profil

    def a_meat_ventral(self):
        """Abscisse de la commissure ventrale du méat sur la sphère apicale."""
        g = self.p.gland
        r = min(abs(g.meat_decalage + g.meat_longueur / 2.0), 0.95 * self.R_a)
        return self.L - self.R_a + float(np.sqrt(self.R_a**2 - r**2))

    def retrait_v(self, a, phi):
        """Retrait (cm, ≥ 0) du V ventral en (a, φ) de chaque sommet.

        Les deux bords de la couronne convergent du frein jusqu'à la commissure ventrale du
        méat : la demi-ouverture angulaire décroît linéairement jusqu'à zéro ; entre eux la
        surface est en retrait, d'autant moins qu'on approche du méat, où le V se fond dans la
        fente. Au pied du V, la crête de la couronne est effacée (elle ne barre pas le V).
        Appliqué après l'échantillonnage, le long des normales : dans le profil, il décalait
        les sections des méridiens voisins (ligne médiane en dents de scie)."""
        g = self.p.gland
        scv, a_m = self.s_c_ventral, self.a_meat_ventral()
        if g.v_frein <= 0 or a_m <= scv + 0.2:
            return np.zeros_like(a)
        t = np.clip((a - scv) / (a_m - scv), 0.0, 1.0)
        w = np.radians(g.largeur_encoche) * (1.0 - t) + 1e-3
        dphi = np.abs(np.angle(np.exp(1j * (phi - np.pi))))
        dedans = F.transition(1.0 * (1.0 - dphi / w))               # bords nets mais lisses
        # depuis le fond du sillon (sortie de la couronne) : la face postérieure de la crête
        # s'efface avec elle, sans lèvre ni rainure au pied du V
        j = int(np.argmin(np.abs(self.P[:, 0] - np.pi)))
        a_sv = float(self.a_sortie[j, 0]) if np.ndim(self.a_sortie) == 2 else float(self.a_sortie)
        long = F.rampe(a, a_sv - 0.1, scv - 0.05) * (1.0 - F.rampe(a, a_m - 0.15, a_m + 0.05))
        crete = 0.8 * g.saillie_couronne * (1.0 - t) ** 2
        creux = g.v_frein * (1.0 - t) ** 0.6
        return (creux + crete) * dedans * long

    def abaissement(self, a):
        """Translation ventrale progressive depuis la couronne jusqu’à la pointe.

        Rampe cubique douce (pente maximale 1,5 fois la pente moyenne) étalée jusqu'à la pointe :
        arrêtée au début de la sphère apicale, elle cassait le profil juste avant la calotte
        (creux dessus, marche dessous)."""
        t = np.clip((a - self.s_c) / np.maximum(self.L - self.s_c, 1e-6), 0.0, 1.0)
        return self.p.gland.abaissement_apical * t * t * (3.0 - 2.0 * t)

    # ---------------------------------------------------------------- assemblage
    def coeur(self, a, conge):
        """Profil de la verge sans prépuce : tige, sillon, couronne, gland, frein, raphé.

        Renvoie (ρ, H) où H ∈ [0, 1] est le poids « gland » (transition tige → gland) ;
        conserve aussi l'enveloppe des coupes (self.env), sur laquelle on mesure h et w.
        """
        g, d, cp = self.p.gland, self.p.details, self.p.coupe
        P, L, x1, Rc = self.P, self.L, self.s_c, self.R_c
        env = self.enveloppe(a)
        self.env = env
        # sillons (planche C) : entre les corps caverneux, et de part et d'autre du spongieux
        Ds = demi_ouverture_spongieux(self.delta_s, self.R_s)
        tige = env * (1.0 - cp.sillon_dorsal * F.bosse_angulaire(P, np.radians(14)))
        tige = tige * (1.0 - cp.sillons_ventraux * (F.bosse_angulaire(P - np.pi - Ds, 0.35 * Ds)
                                                    + F.bosse_angulaire(P - np.pi + Ds, 0.35 * Ds)))
        # sillon balano-préputial au pied de la couronne, interrompu par le frein
        tige = tige - g.profondeur_sillon * F.gaussienne(a - self.pied, self.w_sul / 4.0) \
            * (1.0 - 0.85 * F.bosse_angulaire(P - np.pi, np.radians(12)))
        # la tige s'efface sous la couronne à partir du point de sortie ; union lisse avec le gland
        a_s = self.a_sortie
        tige = tige - 4.0 * F.rampe(a, a_s, x1 + 0.3 * Rc + 0.1)
        rho = F.lisse_max(tige, self.profil_gland(a), 0.08)
        H = F.rampe(a, a_s - 0.12, a_s + 0.05)
        scv = self.s_c_ventral
        # frein : pli médian ventral qui franchit le sillon et monte dans le V jusqu'au méat
        a_m = self.a_meat_ventral()
        haut = max(a_m - scv, 0.1 * (L - scv)) if g.v_frein > 0 else 0.1 * (L - scv)
        rho = rho + g.frein * F.bosse_angulaire(P - np.pi, np.radians(7)) \
            * F.creneau(a, scv - 1.0, scv + haut, 0.6 * (L - scv))
        # raphé ventral de la tige
        rho = rho + d.raphe * F.bosse_angulaire(P - np.pi, np.radians(4)) \
            * F.creneau(a, conge + 0.4, scv - 1.0, 0.6)
        return rho, H


def _conge(a, f):
    """Congé G2 entre paroi et tige : F(0) = f (pente verticale), F(f) = 0 (pente et courbure nulles)."""
    if f <= 0:
        return np.zeros_like(a)
    x = np.clip(1.0 - a / f, 0.0, 1.0)
    return f * (1.0 - F.quart_superellipse(x, 3.0))


# =========================================================================== construction
def construire_verge(p) -> ResultatVerge:
    g, pr, so, m, ep = p.gland, p.prepuce, p.socle, p.maillage, p.epaisseurs
    nphi = max(16, int(round(m.resolution_angulaire / 4.0)) * 4)
    nt = int(m.resolution_axiale)
    phi = 2.0 * np.pi * np.arange(nphi) / nphi
    # le plan proximal est à la fin du congé de raccord avec le pubis (ou du fond arrondi)
    f = so.rayon_raccord if so.present else 0.0
    r_p = 0.25 * (ep.dorsale_proximale + ep.ventrale_proximale + p.largeurs.proximale)
    a0 = 0.0 if so.present else min(0.4, 0.3 * r_p)
    a_p = f if so.present else a0
    prof = Profil(p, phi, a_p)
    P, L, Lg = prof.P, prof.L, prof.Lg
    remarques = []
    cp = p.coupe
    for nom, h in (("proximal", ep.ventrale_proximale), ("intermédiaire", ep.ventrale_intermediaire),
                   ("pré-coronal", ep.ventrale_distale)):
        if cp.decalage_spongieux + cp.rayon_spongieux > h + 1e-9:
            remarques.append(tr("Plan {nom} : le corps spongieux dépasse le contour (δ_s + R_s > h_v) ; "
                                "épaisseur ventrale portée à {h:.2f} cm.", nom=tr(nom),
                                h=cp.decalage_spongieux + cp.rayon_spongieux))

    # ------------------------------------------------------------ prépuce : bord libre
    longueur_tige = prof.a_c0 - prof.a_p
    reserve = max(pr.longueur_peau - longueur_tige, 0.0) if pr.peau_continue else 0.0
    glissement = 0.0
    if pr.present:
        t_p = pr.epaisseur
        w_lip = float(np.clip(0.8 * t_p, 0.06, 0.3 * Lg))
        a_fin_drape = L + t_p + pr.debord
        # rétracté : bord juste derrière la couronne, reculé du feuillet interne déplié
        recul = pr.recul * (1.0 - pr.couverture)
        a_retracte = prof.s_oblique - prof.w_rim - 0.15 - recul      # (nφ, 1)
        moy_retracte = float(a_retracte.mean())
        bord_max = a_fin_drape - w_lip - 0.03
        e_moy = moy_retracte + pr.couverture * (bord_max - moy_retracte)
        glissement = min(0.5 * reserve, max(0.0, bord_max - e_moy))
        e_moy += glissement
        couverture_effective = pr.couverture + glissement / max(bord_max - moy_retracte, 1e-9)
        # le bord suit l'obliquité de la couronne tant qu'il est loin de la pointe
        attenuation = 1.0 - F.rampe(e_moy, L - 0.6 * Lg, L - 0.35 * Lg)
        bord = e_moy + (a_retracte - moy_retracte) * attenuation    # (nφ, 1)
        # Le feuillet interne reste inséré sur le frein quand les flancs reculent.
        # Le bord dessine deux pans symétriques qui convergent vers cette insertion.
        insertion = prof.s_c_ventral + 0.35 * (L - prof.s_c_ventral)
        # Rétracté, le bord garde toujours deux pans qui convergent en V vers le frein, mais
        # le V est borné (1,2 cm) : il ne tire pas une longue languette jusqu'au gland.
        # Le réglage « pans du frein » le dose.
        avance = pr.pans_frein * np.clip(insertion - w_lip - bord, 0.0, 1.2)
        ventral = F.bosse_angulaire(P - np.pi, np.radians(23.0) + 0.12 * avance)
        bord = bord + ventral * avance
        attache = ventral * F.rampe(avance, 0.0, w_lip)
        a_ferme = max(L, e_moy + w_lip)
        couvert = e_moy + w_lip > L + 1e-6
    else:
        a_ferme, couvert = L, False

    # ------------------------------------------------------------ grille axiale fine
    na = int(np.clip(4 * nt, 700, 3000))
    a = np.linspace(a0, a_ferme, na)[None, :]

    rho, H = prof.coeur(a, f)
    rho = rho + _conge(a, f)
    coeur = rho.copy()
    lip = np.ones_like(rho)

    if pr.present:
        # enveloppe drapée : max glissant puis lissage → couvre le sillon sans s'y enfoncer.
        # Calculée sur une grille décimée (pas ≈ 0,03 cm) puis réinterpolée : elle est lisse.
        pas = max(1, int(0.03 / ((a_ferme - a0) / (na - 1))))
        ad = a[0, ::pas]
        dad = ad[1] - ad[0]
        env = maximum_filter1d(coeur[:, ::pas], size=max(3, int(1.0 / dad)), axis=1, mode="nearest")
        env = gaussian_filter1d(env, sigma=0.3 / dad, axis=1, mode="nearest")
        if pas > 1:
            k = np.minimum((a[0] - ad[0]) / dad, len(ad) - 1.000001)
            i = k.astype(np.int64)
            fr = k - i
            env = env[:, i] * (1 - fr) + env[:, np.minimum(i + 1, len(ad) - 1)] * fr
        s_c = prof.s_c
        # le pont au-dessus du sillon n'apparaît que lorsque le prépuce avance sur le gland
        lissage = F.rampe(a, s_c - 3.0, s_c - 1.5) * F.rampe(couverture_effective, 0.0, 0.3)
        epais = t_p * F.rampe(a, s_c - 2.5 - recul, s_c - prof.w_rim - recul)
        corps = coeur + (env - coeur) * lissage + epais
        # au-delà de la couronne, dôme du prépuce qui enveloppe le gland et dépasse la pointe
        zone = (a >= s_c - 1.0) & (a <= s_c + 0.5 * Lg)
        D_k = np.where(zone, coeur, 0.0).max(axis=1, keepdims=True) + t_p
        dome_p = D_k * F.quart_superellipse((a - s_c) / (a_fin_drape - s_c), pr.forme_bout)
        Hd = F.rampe(a, s_c - 0.4, s_c + 0.4)
        drape = (1.0 - Hd) * corps + Hd * dome_p
        # bourrelet du prépuce rétracté, juste derrière le bord libre
        pli = pr.pli * (1.0 - couverture_effective) ** 2 * F.gaussienne(a - (bord - 0.35), 0.25)
        # Sur la ligne du frein, le bourrelet s'amincit et se fond dans le gland.
        # Le relief du frein est déjà porté par la surface sous-jacente (coeur).
        jonction = attache * F.rampe(a, bord - max(0.4, 2 * w_lip), bord + w_lip)
        pli *= 1.0 - attache
        drape += jonction * (coeur - drape)
        # bord libre : quart d'ellipse qui descend de l'enveloppe jusqu'au gland
        x = (a - bord) / w_lip
        lip = np.where(x <= 0.0, 1.0, np.sqrt(np.clip(1.0 - x**2, 0.0, 1.0)))
        if np.any(attache):
            # Les pans du frein s'étalent sur la surface et perdent leur bord abrupt.
            largeur = w_lip + 0.5 * avance * ventral
            t = np.clip((bord + w_lip - a) / largeur, 0.0, 1.0)
            pan = t**2 * (3.0 - 2.0 * t)
            poids_pan = float(attache.max())
            lip = (1.0 - poids_pan) * lip + poids_pan * pan
        relief = drape + pli - coeur
        if pr.relief_bord < 100.0:
            # Atténuer aussi l'épaisseur du double feuillet là où finit le bord.
            # La portion qui dépasse la pointe garde son enveloppe de fermeture.
            zone_bord = F.rampe(a, bord - 1.6 - w_lip, bord - 0.55)
            zone_bord = zone_bord * (1.0 - F.rampe(a, L - 0.25 * Lg, L))
            relief -= (1.0 - pr.relief_bord / 100.0) * zone_bord * np.maximum(relief, 0.0)
        rho = coeur + relief * lip
    if reserve > glissement:
        # La peau excédentaire se fronce sur la tige entre ses deux attaches.
        u = (a - prof.a_p) / longueur_tige
        fenetre = F.rampe(u, 0.05, 0.28) * (1.0 - F.rampe(u, 0.68, 0.95))
        phase = 2 * np.pi * (3.0 * u + 0.1 * np.cos(P) + 0.04 * np.sin(2 * P))
        hauteur = min(pr.epaisseur, 0.065 * (reserve - glissement))
        rho += hauteur * fenetre * (0.5 + 0.5 * np.cos(phase))**2
    rho[:, -1] = 0.0
    rho = np.maximum(rho, 0.0)

    # ------------------------------------------------------------ régions (grille fine)
    # position relative à la couronne → région, par une seule recherche d'intervalle
    d_c = a - prof.s_c
    seuils = np.array([-prof.w_rim - prof.w_sul, -prof.w_rim, 0.35])
    reg = np.array([TIGE, SILLON, COURONNE, GLAND], dtype=np.int8)[np.digitize(d_c, seuils)]
    reg[:, a[0] < f] = RACCORD
    if pr.present:
        reg[(lip > 0.0) & (d_c > -2.5 - recul)] = PREPUCE
    poids_gland = H * (1.0 - lip) if pr.present else H

    # ------------------------------------------------------------ préfixe du méridien
    ap, rp, regp = _prefixe(phi, rho[:, 0], so, a0)
    A = np.concatenate([ap, np.broadcast_to(a, rho.shape)], axis=1)
    R = np.concatenate([rp, rho], axis=1)
    REG = np.concatenate([regp, reg], axis=1)
    PG = np.concatenate([np.zeros_like(rp), np.broadcast_to(poids_gland, rho.shape)], axis=1)

    # ------------------------------------------------------------ ré-échantillonnage
    Ar, Rr, REGr, PGr, Vr = _reechantillonner(A, R, REG, PG, nt)

    # ------------------------------------------------------------ axe et balayage
    r_base = float(rho[:, 0].max() - f)
    ax = p.axe
    axe, rq = construire_axe(p.posture, L, a_ferme + 0.5, r_base,
                             flexion=(a_p, ax.longueur_proximale, ax.longueur_intermediaire,
                                      ax.flexion_proximale, ax.flexion_distale),
                             tangage=getattr(p, "_tangage", None), lacet=getattr(p, "_lacet", None))
    remarques += rq
    X = axe.balayer(Ar.T, Rr.T, phi[None, :])
    if g.abaissement_apical:
        decalage = prof.abaissement(Ar).T
        X -= decalage[..., None] * axe.evaluer(Ar.T)[2]

    idx, quads, tris, uv, quv, tuv = topologie_grille(nt, nphi)
    nb = int(idx[-1, 0]) + 1
    pts = np.empty((nb, 3))
    pts[idx.ravel()] = X.reshape(-1, 3)

    def par_sommet(G):
        """Grille (nt, nφ) → tableau par sommet (les pôles gardent une seule valeur)."""
        out = np.empty(nb, dtype=G.dtype)
        out[idx.ravel()] = np.ascontiguousarray(G).ravel()
        return out

    attributs = {
        "region": par_sommet(REGr.T),
        "poids_gland": par_sommet(PGr.T),
        "axial": par_sommet(Ar.T),
        "angle": par_sommet(np.broadcast_to(phi[None, :], (nt, nphi))),
        "rayon": par_sommet(Rr.T),
        # distance (cm, le long de l'axe) avant le pied du sillon balano-préputial de chaque
        # méridien : > 0 sur la tige, < 0 sur le gland (zones de couleur, rendu/zones.py)
        "avant_sillon": par_sommet(prof.pied[:, 0][None, :] - Ar.T),
    }
    piece = Piece("verge", pts, np.asarray(quads), np.asarray(tris), attributs=attributs,
                  uv=np.asarray(uv), quads_uv=np.asarray(quv), triangles_uv=np.asarray(tuv),
                  grille=(nt, nphi))
    piece.calculer_normales()

    # ------------------------------------------------------------ détails par déplacement
    depl = _veines(p, attributs, prof, f, a[0], coeur, phi, bord if pr.present else None)
    depl += _meat_ou_orifice(p, axe, piece, attributs, prof, couvert, a_ferme,
                             bord if pr.present else None, w_lip if pr.present else 0.0)
    if pr.present:
        _feuillet_interne(pr, attributs, phi, bord, prof)
    if np.any(depl != 0):
        piece.points = piece.points + piece.normales * depl[:, None]
        piece.calculer_normales()
    # V ventral du gland (gland et frein, pas le prépuce qui le couvre). Retrait radial, vers
    # l'axe : le long des normales, la face postérieure de la couronne (normale vers l'arrière)
    # se repliait en une fente au pied du V.
    retrait = prof.retrait_v(attributs["axial"], attributs["angle"]) * attributs["poids_gland"]
    sel = np.nonzero(retrait > 1e-5)[0]
    if len(sel):
        C, T = axe.evaluer(attributs["axial"][sel])[:2]
        r = piece.points[sel] - C
        r -= np.einsum("ij,ij->i", r, T)[:, None] * T
        r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
        piece.points[sel] -= retrait[sel, None] * r
        piece.calculer_normales()

    # ------------------------------------------------------------ contrôles et mesures
    kappa = axe.courbure(a[0])
    risque = kappa * rho.max(axis=0) > 0.97
    if risque.any():
        a_risque = a[0][risque]
        remarques.append(tr("Courbure de l'axe trop forte entre {a:.1f} et {b:.1f} cm : "
                            "auto-intersection probable côté concave.", a=a_risque.min(), b=a_risque.max()))

    regle = _regle_dorsale(piece, attributs, axe, prof.L, nphi, 0.0)
    mesures = {"Longueur à la règle (pubis → pointe)": regle["longueur"],
               "Longueur os pressé (règle enfoncée jusqu'à l'os)": regle["longueur"] + so.coussinet,
               **_mesures(prof, a.ravel(), coeur, phi, axe, piece, attributs, f, nphi)}
    reperes = _reperes(prof, axe, phi)
    reperes["regle_dorsale"] = regle
    # verge vue comme une chaîne de sphères le long de l'axe (contacts avec le scrotum)
    # le premier centimètre est la jonction péno-scrotale : le sac y est attaché, pas en contact
    s_ch = np.arange(max(f, 0.0) + 1.0, a_ferme, 0.2)
    C_ch, _, N_ch, _ = axe.evaluer(s_ch)
    if g.abaissement_apical:
        C_ch -= prof.abaissement(s_ch).mean(axis=0)[:, None] * N_ch
    # Chaque section, plus ou moins aplatie, est couverte par une rangée de sphères de la taille
    # de sa demi-hauteur, alignées en travers (une seule sphère englobante déborderait sous une
    # verge large et écraserait le sac) ; centre décalé vers le côté le plus épais.
    cphi, sphi = np.cos(phi)[:, None], np.sin(phi)[:, None]
    yv = rho * cphi
    o = np.interp(s_ch, a[0], 0.5 * (yv.max(axis=0) + yv.min(axis=0)))
    bh = np.interp(s_ch, a[0], 0.5 * (yv.max(axis=0) - yv.min(axis=0)))
    ah = np.interp(s_ch, a[0], np.abs(rho * sphi).max(axis=0))
    _, _, _, B_ch = axe.evaluer(s_ch)
    C_l, r_l = [], []
    for k in range(len(s_ch)):
        c0 = C_ch[k] + o[k] * N_ch[k]
        reste = max(ah[k] - bh[k], 0.0)
        nb = int(np.ceil(reste / max(0.5 * bh[k], 1e-3)))
        for x in np.linspace(-reste, reste, 2 * nb + 1) if nb else [0.0]:
            C_l.append(c0 + x * B_ch[k])
            r_l.append(bh[k] if nb else max(ah[k], bh[k]))
    C_ch, r_ch = np.array(C_l), np.array(r_l)
    infos = {
        "rayon_base_ventral": float(coeur[np.argmin(np.abs(phi - np.pi)), 0] - f),
        "rayon_base": r_base,
        "a_ferme": a_ferme,
        "couvert": couvert,
        "reperes": reperes,
        "spheres": (C_ch, r_ch),
        "socle": _paroi_socle(phi, coeur[:, 0], so) if so.present else None,
        "profil": prof,        # pour l'anatomie interne
        "f": f,
        "peau": _grille_peau(Ar, Rr, REGr, a[0], coeur, phi, axe, prof, g, idx, nt, a_p, so.present),
    }
    return ResultatVerge(piece, axe, mesures, remarques, infos)


def _grille_peau(Ar, Rr, REGr, a, coeur, phi, axe, prof, g, idx, nt, a_p, socle):
    """Données de la peau simulée (peau.py), sur la grille (nt, nφ) du maillage :
    abscisse, région, rayon du corps sous la peau (sans prépuce) et point de l'axe."""
    nphi = len(phi)
    corps = np.empty_like(Ar)
    for j in range(nphi):
        corps[j] = np.where(Ar[j] >= a[0], np.interp(Ar[j], a, coeur[j]), Rr[j])
    C = axe.balayer(Ar.T, np.zeros_like(Ar.T), phi[None, :])
    if g.abaissement_apical:
        C = C - prof.abaissement(Ar).T[..., None] * axe.evaluer(Ar.T)[2]
    return {"idx": idx, "axial": Ar.T, "rayon": Rr.T, "region": REGr.T, "corps": corps.T,
            "centre": C, "L": prof.L, "R_a": prof.R_a, "a_p": a_p if socle else a[0]}


# --------------------------------------------------------------------------- préfixe
def _prefixe(phi, r_in, so, a0):
    """Partie paramétrique du méridien avant la tige.

    Avec socle : centre du dos → bord arrondi → tranche → bord arrondi → face avant bombée
    jusqu'au départ du congé (a = 0, ρ = r_in). Sans socle : fond plat arrondi.
    Les arcs sont des quarts de superellipse d'exposant 3 (raccords G2 avec les droites).
    Renvoie (a, ρ, région) de forme (nφ, n_prefixe), sans le dernier point (= premier
    point du profil).
    """
    nphi = len(phi)
    r_in = r_in[:, None]
    if so.present:
        from .pubis import recul, relief_socle
        R_w = contour_socle(phi, so)[:, None]
        e = min(so.arrondi, 0.45 * so.epaisseur)
        R_w = np.maximum(R_w, r_in + e + 1.0)
        relief = relief_socle(so)
        sin_p, cos_p = np.sin(phi)[:, None], np.cos(phi)[:, None]
        # recul de la face avant au bord (par méridien) : mont du pubis + relief du bas
        H_m = recul(-(R_w - e) * sin_p, (R_w - e) * cos_p, r_in, R_w - e, so.bombement, relief)
        D = max(so.epaisseur, float(np.max(H_m)) + 2 * e + 0.3)
        u = np.linspace(0.0, 1.0, 40)[None, :]
        c, s = F.arc_superellipse(18, 3.0)
        c, s = c[None, :], s[None, :]
        # dos (a = −D) : du centre vers le bord
        a1, r1 = np.full((nphi, 40), -D), u * (R_w - e)
        # arrondi arrière : de (−D, R_w−e) à (−D+e, R_w)
        a2, r2 = (-D + e) - e * c, (R_w - e) + e * s
        # tranche
        v = np.linspace(0.0, 1.0, 14)[None, :]
        a3, r3 = (-D + e) + v * ((-H_m - e) - (-D + e)), np.broadcast_to(R_w, (nphi, 14))
        # arrondi avant : de (−H_m−e, R_w) à (−H_m, R_w−e)
        a4, r4 = (-H_m - e) + e * s, (R_w - e) + e * c
        # face avant : de R_w−e à r_in ; champ de hauteur commun avec le scrotum (pubis.py),
        # pentes radiales nulles aux deux bouts
        w = np.linspace(0.0, 1.0, 64)[None, :]
        r5 = (R_w - e) + w * (r_in - (R_w - e))
        a5 = -recul(-r5 * sin_p, r5 * cos_p, r_in, R_w - e, so.bombement, relief)
        bc = lambda x: np.broadcast_to(x, (nphi, x.shape[1]))  # noqa: E731
        A = np.concatenate([bc(a1), bc(a2)[:, 1:], bc(a3)[:, 1:], bc(a4)[:, 1:], bc(a5)[:, 1:-1]], axis=1)
        Rr = np.concatenate([bc(r1), bc(r2)[:, 1:], bc(r3)[:, 1:], bc(r4)[:, 1:], bc(r5)[:, 1:-1]], axis=1)
    else:
        e = a0
        u = np.linspace(0.0, 1.0, 24)[None, :]
        a1, r1 = np.zeros((nphi, 24)), u * (r_in - e)
        c, s = F.arc_superellipse(16, 3.0)
        c, s = c[None, :], s[None, :]
        a2, r2 = e - e * c, (r_in - e) + e * s
        A = np.concatenate([a1, np.broadcast_to(a2, (nphi, a2.shape[1]))[:, 1:-1]], axis=1)
        Rr = np.concatenate([r1, r2[:, 1:-1]], axis=1)
    reg = np.full(A.shape, SOCLE if so.present else RACCORD, dtype=np.int8)
    return A, Rr, reg


def _paroi_socle(phi, r_in, so):
    """Données de la face avant du socle (mêmes formules que `_prefixe`) :
    (φ, r_in, R_w, e, H_m, relief du bas) ; voir pubis.recul."""
    from .pubis import relief_socle
    e = min(so.arrondi, 0.45 * so.epaisseur)
    R_w = np.maximum(contour_socle(phi, so), r_in + e + 1.0)
    return phi, np.asarray(r_in, dtype=float), R_w, e, so.bombement, relief_socle(so)


# --------------------------------------------------------------------------- échantillonnage
def _reechantillonner(A, R, REG, PG, nt):
    """Ré-échantillonne chaque méridien à nt points par abscisse curviligne pondérée.

    Longueur effective d'un segment = poids(région) × (longueur + LONGUEUR_COUDE × angle
    tourné), la densité étant lissée le long du méridien. Ainsi les arrondis serrés
    (couronne, bord du prépuce, pointe) reçoivent plus de sections que la tige droite.
    Vectorisé sur tous les méridiens à la fois (une seule recherche dichotomique globale).
    """
    nphi, nd = A.shape
    dA, dR = np.diff(A, axis=1), np.diff(R, axis=1)
    lon = np.hypot(dA, dR)
    # angle tourné entre segments consécutifs ≈ |û − v̂| = 2 sin(θ/2) (sans trigonométrie)
    inv = 1.0 / np.maximum(lon, 1e-12)
    ux, uy = dA * inv, dR * inv
    virage = np.hypot(ux[:, 1:] - ux[:, :-1], uy[:, 1:] - uy[:, :-1])
    tour = np.zeros_like(lon)
    tour[:, 1:] += 0.5 * virage
    tour[:, :-1] += 0.5 * virage
    poids = POIDS_REGION[np.maximum(REG[:, 1:], REG[:, :-1])]
    eff = poids * (lon + LONGUEUR_COUDE * tour)
    densite = eff / np.maximum(lon, 1e-9)
    for _ in range(2):   # deux moyennes glissantes ≈ lissage gaussien, en O(n)
        densite = uniform_filter1d(densite, size=11, axis=1, mode="nearest")
    eff = densite * lon + 1e-9
    W = np.concatenate([np.zeros((nphi, 1)), np.cumsum(eff, axis=1)], axis=1)
    W /= W[:, -1:]
    # recherche globale : on décale chaque ligne de 2 pour obtenir une suite croissante
    decal = 2.0 * np.arange(nphi)[:, None]
    cibles = (np.linspace(0.0, 1.0, nt)[None, :] + decal).ravel()
    pos = np.interp(cibles, (W + decal).ravel(), np.arange(nphi * nd, dtype=float))
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, nphi * nd - 1)
    fr = (pos - i0)
    i1 = np.minimum(i0 + 1, nphi * nd - 1)
    i1 = np.where((i1 % nd) == 0, i0, i1)   # ne jamais déborder sur la ligne suivante

    def lin(G):
        g = G.ravel()
        return (g[i0] * (1 - fr) + g[i1] * fr).reshape(nphi, nt)

    Ar, Rr, PGr = lin(A), lin(R), lin(PG)
    REGr = REG.ravel()[np.where(fr < 0.5, i0, i1)].reshape(nphi, nt)
    Rr[:, 0] = 0.0
    Rr[:, -1] = 0.0
    Vr = np.broadcast_to(np.linspace(0, 1, nt)[None, :], (nphi, nt))
    return Ar, Rr, REGr, PGr, Vr


# --------------------------------------------------------------------------- détails
def _feuillet_interne(pr, attr, phi, bord, prof):
    """Prépuce rétracté et reculé : la peau entre le bourrelet et le sillon est le feuillet
    interne déplié (plus fin, plus rosé). Attribut « muqueuse » (0–1) pour la couleur."""
    n = len(attr["axial"])
    recul = pr.recul * (1.0 - pr.couverture)
    if recul < 0.2:
        return
    a = attr["axial"]
    b = np.interp(attr["angle"], phi, bord[:, 0], period=2.0 * np.pi)
    sillon = np.interp(attr["angle"], phi, prof.s_oblique[:, 0], period=2.0 * np.pi) - prof.w_rim
    m = F.rampe(a - b, 0.05, 0.35) * (1.0 - F.rampe(a - sillon, -0.2, 0.1))
    attr["muqueuse"] = (0.6 * F.rampe(recul, 0.2, 1.0) * m * (1.0 - attr["poids_gland"])).astype(float) \
        if n else np.zeros(0)


def _veines(p, attr, prof, f, a_grille, coeur, phi, bord):
    """Veines superficielles (voir veines.py) : réseau ramifié, déplacement normal des
    sommets de la tige, du raccord et du prépuce ; visibilité rangée dans attr["veine"]."""
    d = p.details
    n = len(attr["axial"])
    depl = np.zeros(n)
    attr["veine"] = np.zeros(n)
    if not d.veines:
        return depl
    # rayon moyen de la tige le long de l'axe (métrique du plan déroulé), tous les 0,1 cm
    pas = 0.1
    a_tab = np.arange(a_grille[0], a_grille[-1], pas)
    r_tab = np.interp(a_tab, a_grille, coeur.mean(axis=0))
    rayon_moyen = (float(a_tab[0]), pas, r_tab)
    a_deb = 0.0 if p.socle.present else float(a_grille[0])
    a_fin = float(prof.s_c.min()) - prof.w_rim - prof.w_sul
    if bord is not None and float(bord.min()) - 0.4 > a_fin:
        a_fin = float(bord.min()) - 0.4                 # le prépuce couvre le gland : veines dessus
    reseau = V.generer_reseau(d, rayon_moyen, a_deb, a_fin)
    a, ph, r, reg = attr["axial"], attr["angle"], attr["rayon"], attr["region"]
    masque = np.isin(reg, (TIGE, RACCORD, PREPUCE)) & (a > a_deb - 0.2) & (a < a_fin + 0.3)
    if not masque.any():
        return depl
    h, vis = V.relief(reseau, a[masque], ph[masque], r[masque], d, a_deb, a_fin)
    depl[masque] = h
    attr["veine"][masque] = vis
    return depl


def _meat_ou_orifice(p, axe, piece, attr, prof, couvert, a_ferme, bord, w_lip):
    """Méat urétral (fente sagittale) ou orifice du prépuce, creusés selon la normale.

    Coordonnées locales dans le plan tangent à la pointe : y dorsal (N), x latéral (B).
    Fente en amande : u = 1 − ((y − y_c)/(ℓ/2))², profondeur h·u·exp(−x²/2σ²) avec σ ∝ √u (la
    fente s'effile aux commissures) et deux lèvres légèrement bombées ; seuls les sommets dont
    la normale regarde vers l'avant sont touchés.
    """
    g, pr = p.gland, p.prepuce
    n = piece.nb_sommets
    depl = np.zeros(n)
    a_pointe = a_ferme if couvert else prof.L
    C, T, N, B = axe.evaluer(np.array([a_pointe]))
    C, T, N, B = C[0], T[0], N[0], B[0]
    C = C - g.abaissement_apical * N
    rel = piece.points - C
    x, y = rel @ B, rel @ N
    face = F.rampe(piece.normales @ T, 0.2, 0.7) * (attr["axial"] > a_pointe - 2.0)
    if couvert:
        if pr.orifice <= 0:
            return depl
        rr = np.hypot(x, y)
        th = np.arctan2(x, y)
        plis = 1.0 + 0.35 * np.cos(9 * th) * F.rampe(rr, 0.03, 0.12)
        depl = -pr.orifice * F.gaussienne(rr, 0.16) * plis * face
    else:
        if g.meat_profondeur <= 0 or g.meat_longueur <= 0:
            return depl
        expose = np.ones(n) if bord is None else F.rampe(attr["axial"], float(np.max(bord)) + w_lip,
                                                          float(np.max(bord)) + w_lip + 0.1)
        demi = g.meat_longueur / 2.0
        yy = (y + g.meat_decalage) / demi
        u = np.clip(1.0 - yy**2, 0.0, 1.0)
        # fente en amande : largeur et profondeur s'effilent jusqu'à zéro aux deux commissures
        sigma = 0.5 * g.meat_largeur * np.maximum(np.sqrt(u), 0.12)
        creux = g.meat_profondeur * u * F.gaussienne(x, sigma)
        # deux lèvres à peine bombées de part et d'autre de la fente
        levres = 0.12 * g.meat_profondeur * np.sqrt(u) * (F.gaussienne(x - 2.2 * sigma, 1.2 * sigma)
                                                          + F.gaussienne(x + 2.2 * sigma, 1.2 * sigma))
        depl = (levres - creux) * face * expose
        attr["region"][(depl < -0.25 * g.meat_profondeur)] = MEAT
    return depl


# --------------------------------------------------------------------------- mesures
def _colonne(G, a, x):
    """Valeurs de la grille G (nφ, na) à l'abscisse x, par interpolation linéaire en a."""
    j = int(np.clip(np.searchsorted(a, x), 1, len(a) - 1))
    t = float(np.clip((x - a[j - 1]) / (a[j] - a[j - 1]), 0.0, 1.0))
    return G[:, j - 1] * (1.0 - t) + G[:, j] * t


def _mesures(prof, a, coeur, phi, axe, piece, attr, f, nphi):
    """Mesures prises sur le modèle construit, avec les notations du schéma.

    h et w sont mesurés sur le contour des coupes (hors sillons, raphé et veines) ; les
    circonférences sur la surface sans les détails par déplacement.
    """
    env = prof.env
    m = {"Longueur totale (axe)": prof.L}
    sin_phi = np.abs(np.sin(phi))
    for ind, nom, x in (("p", "proximal", prof.a_p), ("i", "intermédiaire", prof.a_i),
                        ("d", "pré-coronal", prof.a_d)):
        r = _colonne(env, a, x)
        m[f"h_d,{ind} · épaisseur dorsale"] = float(r[0])
        m[f"h_v,{ind} · épaisseur ventrale"] = float(r[nphi // 2])
        m[f"w_{ind} · largeur"] = float(2.0 * np.max(r * sin_phi))
        m[f"Circonférence plan {nom}"] = float(F.perimetre_polaire(_colonne(coeur, a, x), phi))
    m["Circonférence de la couronne"] = _perimetre_couronne(prof, a, coeur, phi)
    dec = slice(None, None, 3)
    aire_s = F.aire_polaire(coeur[:, dec], phi)
    m["Volume de la tige et du gland"] = float(np.trapezoid(aire_s[a[dec] >= f], a[dec][a[dec] >= f]))
    # angles sagittaux entre plans successifs (les normales des plans sont les tangentes)
    tg = np.degrees(np.interp([prof.a_p, prof.a_i, prof.a_d], axe.s, axe.tangage))
    m["Angle sagittal plan p → plan i (°)"] = float(tg[1] - tg[0])
    m["Angle sagittal plan i → plan pré-coronal (°)"] = float(tg[2] - tg[1])
    # longueurs dorsale et ventrale le long de la surface (méridiens φ = 0 et φ = π)
    nt, _ = piece.grille
    idx, *_ = topologie_grille(nt, nphi)
    for nom, j in (("Longueur dorsale (surface)", 0), ("Longueur ventrale (surface)", nphi // 2)):
        col = idx[:, j]
        pts = piece.points[col][attr["axial"][col] >= 0.0]
        m[nom] = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    _, T, _, _ = axe.evaluer(np.array([prof.L]))
    m["Angle final / horizontale (°)"] = float(np.degrees(np.arcsin(np.clip(T[0, 1], -1, 1))))
    k = axe.courbure()
    kmax = float(k[axe.s <= prof.L].max())
    m["Rayon de courbure minimal de l'axe"] = (1.0 / kmax) if kmax > 1e-6 else float("inf")
    return m


def _regle_dorsale(piece, attr, axe, L, nphi, a0):
    """Longueur qu'une personne lirait avec une règle droite posée sur le dos de la verge.

    Protocole clinique « sans appuyer » (NBPEL) : le zéro de la règle est à la jonction
    peau du pubis / verge côté dorsal ; on lit la graduation en face de la pointe du gland.
    Ici : J = point du méridien dorsal à l'abscisse a0 = 0 (paroi pubienne ; sans socle,
    bord de la base plate), direction d = J → pointe, et longueur = projection maximale
    des points de la verge sur d (le plan perpendiculaire à la règle qui touche la pointe).
    Sur une verge courbée c'est la corde, plus courte que la longueur le long de la peau.

    Renvoie aussi de quoi dessiner la règle : décalée vers le haut (côté dorsal) juste
    au-dessus de la peau, pour ne pas la traverser.
    """
    nt, _ = piece.grille
    idx, *_ = topologie_grille(nt, nphi)
    col = idx[:, 0]
    ax = attr["axial"][col]
    P = piece.points[col]
    k = int(np.clip(np.searchsorted(ax, a0, side="right"), 1, len(ax) - 1))   # bord du disque si base plate
    t = float(np.clip((a0 - ax[k - 1]) / max(ax[k] - ax[k - 1], 1e-9), 0.0, 1.0))
    J = P[k - 1] * (1.0 - t) + P[k] * t
    pts = piece.points[attr["axial"] >= a0]
    Cfin, *_ = axe.evaluer(np.array([L]))
    d = Cfin[0] - J
    for _ in range(2):              # la pointe réelle peut être un peu hors de l'axe
        d = d / np.linalg.norm(d)
        proj = (pts - J) @ d
        d = pts[np.argmax(proj)] - J
    d = d / np.linalg.norm(d)
    longueur = float(np.max((pts - J) @ d))
    _, _, N0, _ = (v[0] for v in axe.evaluer(np.array([max(a0, 0.0)])))
    n = N0 - (N0 @ d) * d
    n = n / np.linalg.norm(n)
    hauteur = float(max(np.max((pts - J) @ n), 0.0)) + 0.3
    return {"longueur": longueur, "origine": J, "direction": d, "normale": n, "hauteur": hauteur}


def _reperes(prof, axe, phi):
    """Éléments de construction du schéma, en coordonnées du monde, pour l'affichage.

    * plans de référence : contour de la coupe dans chaque plan (schéma A / B) ;
    * couronne : ligne des sommets de la couronne (oblique) ;
    * axe longitudinal et axe du corps spongieux (décalé de δ_s côté ventral) ;
    * coupe dans chaque plan (schéma C) : corps spongieux (δ_s, R_s), urètre et corps
      caverneux (deux disques sur l'horizontale de l'axe, de taille déduite de h_d et w).
    """
    nphi = len(phi)
    t = np.linspace(0.0, 2.0 * np.pi, 49)
    plans, corps = [], []
    for nom, x in (("Plan proximal", prof.a_p), ("Plan intermédiaire", prof.a_i),
                   ("Plan pré-coronal", prof.a_d)):
        ax = np.full((nphi, 1), x)
        r = prof.enveloppe(ax)[:, 0]
        X = axe.balayer(np.full(nphi, x), r, phi)
        plans.append((nom, np.vstack([X, X[:1]])))
        C, _, N, B = (v[0] for v in axe.evaluer(np.array([x])))
        h_d, _, w = (float(v) for v in prof.cotes(np.array(x)))
        r_cc = min(0.42 * 0.5 * w, 0.72 * h_d)
        cercles = [(0.0, -prof.delta_s, prof.R_s), (0.0, -prof.delta_s, 0.2 * prof.R_s),
                   (1.05 * r_cc, 0.0, r_cc), (-1.05 * r_cc, 0.0, r_cc)]
        for u0, v0, rr in cercles:
            u, v = u0 + rr * np.sin(t), v0 + rr * np.cos(t)
            corps.append(C + v[:, None] * N + u[:, None] * B)
    # ligne de la couronne (sommets du bourrelet, selon φ)
    Xc = axe.balayer(prof.s_c[:, 0], prof.rho_top[:, 0], phi)
    s = np.linspace(prof.a_p, prof.L, 160)
    Ca, _, Na, _ = axe.evaluer(s)
    sp = s <= prof.a_c0
    return {"plans": plans, "couronne": np.vstack([Xc, Xc[:1]]), "corps": corps,
            "axe": Ca, "axe_spongieux": Ca[sp] - prof.delta_s * Na[sp]}


def _perimetre_couronne(prof, a, coeur, phi):
    """Longueur du ruban posé sur le bourrelet : pour chaque φ, sommet du profil près de
    la couronne (a*, ρ*), puis longueur du polygone 3D fermé passant par ces sommets."""
    zone = (a[None, :] >= prof.s_c - prof.w_rim) & (a[None, :] <= prof.s_c + 0.4 * prof.Lg)
    r = np.where(zone, coeur, -1.0)
    j = r.argmax(axis=1)
    rs = r[np.arange(len(phi)), j]
    As = a[j]
    pts = np.stack([rs * np.sin(phi), rs * np.cos(phi), As], axis=-1)
    return float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
