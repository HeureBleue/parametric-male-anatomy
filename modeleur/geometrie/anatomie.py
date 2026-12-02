"""Anatomie interne tirée de la surface : corps caverneux, albuginée, corps spongieux, gland,
urètre, fascia de Buck, racines, bulbe et vaisseaux. Voir docs/anatomie_physique.md.

Principe
--------
Les paramètres visibles décrivent l'état érigé. Section par section, le long du même axe que
la surface, on place à l'intérieur du contour extérieur ρ(a, φ) :

* la peau et le dartos (épaisseur e_peau), puis le fascia de Buck (e_buck) : contour
  intérieur ρ_in = ρ − e_peau − e_buck, qui contient les trois corps et les vaisseaux dorsaux ;
* le corps spongieux : disque de centre (0, −δ_s), de rayon R_s − (e_peau + e_buck), comme
  dans le schéma C ;
* les deux corps caverneux : superellipses symétriques qui remplissent la partie dorsale
  de ρ_in de part et d'autre de la cloison, puis repoussées hors du spongieux et des
  vaisseaux dorsaux ; l'albuginée en est la paroi, d'épaisseur variable autour de la section
  (épaisse en dorsal, fine en ventral) ;
* le gland : la surface du gland, sous une peau très fine ; les pointes des corps caverneux
  s'y enfoncent.

En arrière de la paroi pubienne (a < 0), les corps caverneux deviennent les racines (crura),
qui s'écartent et descendent vers les branches ischio-pubiennes, et le spongieux s'élargit en
bulbe entre elles.

Coordonnées de section : x latéral (le long de B), y dorsal (le long de N) ; un point (x, y)
à l'abscisse a correspond à ρ = √(x² + y²), φ = atan2(x, y) dans le balayage de l'axe.
Chaque organe est une pièce fermée et orientée (normales sortantes).
"""
from __future__ import annotations

import numpy as np

from . import fonctions as F
from .maillage import Piece, topologie_grille, volume_signe

N_CONTOUR = 64            # points par contour d'organe
ORGANES = {               # nom : (libellé, couleur, rang de dessin en coupe)
    "buck": ("Fascia de Buck et tissu lâche", "#e6d8bc", 1),
    "gland": ("Gland (tissu spongieux)", "#c75a63", 2),
    "albuginee": ("Albuginée", "#f3efe6", 3),
    "spongieux": ("Corps spongieux et bulbe", "#c75a63", 4),
    "caverneux": ("Corps caverneux (tissu érectile)", "#8e2328", 5),
    "uretre": ("Urètre", "#f2c4bc", 6),
    "veine_dorsale": ("Veine dorsale profonde", "#3d5394", 6),
    "arteres": ("Artères dorsales et caverneuses", "#d23a2c", 6),
}


# =========================================================================== outils
def _lisser(C, fois=2):
    for _ in range(fois):
        C = 0.25 * np.roll(C, 1, axis=0) + 0.5 * C + 0.25 * np.roll(C, -1, axis=0)
    return C


def _repousser(C, centre, rayon):
    """Déplace hors du disque (centre, rayon) les points de C qui y sont."""
    d = C - centre
    n = np.hypot(d[:, 0], d[:, 1])
    dedans = n < rayon
    if dedans.any():
        n = np.maximum(n, 1e-9)
        C = C.copy()
        C[dedans] = centre + d[dedans] * (rayon / n[dedans])[:, None]
    return C


def _borner(C, phi, rin):
    """Ramène dans le contour polaire ρ_in(φ) (marge 0,01 cm) les points qui en sortent."""
    r = np.hypot(C[:, 0], C[:, 1])
    ang = np.arctan2(C[:, 0], C[:, 1])
    lim = np.interp(ang, phi, rin, period=2 * np.pi) - 0.01
    k = np.where(r > lim, np.maximum(lim, 0.0) / np.maximum(r, 1e-9), 1.0)
    return C * k[:, None]


def _superellipse(c, A, B, n=2.6, N=N_CONTOUR):
    t = 2.0 * np.pi * np.arange(N) / N
    ct, st = np.cos(t), np.sin(t)
    return np.stack([c[0] + A * np.sign(ct) * np.abs(ct) ** (2.0 / n),
                     c[1] + B * np.sign(st) * np.abs(st) ** (2.0 / n)], axis=1)


def _ellipse(c, A, B, N=N_CONTOUR):
    t = 2.0 * np.pi * np.arange(N) / N
    return np.stack([c[0] + A * np.cos(t), c[1] + B * np.sin(t)], axis=1)


def _hauteur(phi, rin, x, dorsal=True):
    """Ordonnée du contour polaire ρ_in à l'abscisse latérale x (> 0), côté dorsal ou ventral."""
    m = (phi <= np.pi / 2) if dorsal else (phi >= np.pi / 2) & (phi <= np.pi)
    xs, ys = rin[m] * np.sin(phi[m]), rin[m] * np.cos(phi[m])
    o = np.argsort(xs)
    return float(np.interp(x, xs[o], ys[o]))


def _arrondi_bout(u, debut):
    """Facteur ≤ 1 qui referme en douceur un tube sur la fin de son parcours (u ∈ [0, 1])."""
    v = np.clip((u - debut) / max(1.0 - debut, 1e-9), 0.0, 1.0)
    return np.sqrt(np.clip(1.0 - v**2, 0.0, 1.0))


def anneaux_axe(axe, a, contours, abaissement=None):
    """Contours (K, N, 2) en coordonnées de section aux abscisses a (K,) → anneaux 3D (K, N, 3)."""
    C = np.asarray(contours, float).copy()
    if abaissement is not None:
        C[:, :, 1] -= np.asarray(abaissement)[:, None]
    rho = np.hypot(C[..., 0], C[..., 1])
    phi = np.arctan2(C[..., 0], C[..., 1])
    aa = np.broadcast_to(np.asarray(a, float)[:, None], rho.shape)
    return axe.balayer(aa, rho, phi)


def arc_racine(sigma, R):
    """Trajet d'une racine derrière la paroi pubienne, par sa longueur σ depuis a = 0 : elle
    recule en quart de cercle de rayon R, puis descend tout droit. Renvoie (a, chute, θ),
    θ étant l'angle dont la direction a tourné (0 : vers l'arrière, π/2 : vers le bas)."""
    sigma = np.asarray(sigma, float)
    th = np.minimum(sigma / R, np.pi / 2)
    a = -R * np.sin(th)
    chute = R * (1.0 - np.cos(th)) + np.maximum(sigma - R * np.pi / 2, 0.0)
    return a, chute, th


def anneaux_racine(axe, a, centres, rel, theta):
    """Anneaux d'un organe qui quitte l'axe derrière la paroi pubienne (a ≤ 0) : centres (K, 2)
    en coordonnées de section à l'abscisse a (prolongement rectiligne de l'axe), contours
    relatifs (K, N, 2) posés dans le plan perpendiculaire au trajet, tourné de θ autour de
    l'axe latéral."""
    C0, T0, N0, B0 = [v[0] for v in axe.evaluer(np.array([0.0]))]
    a, th = np.asarray(a, float), np.asarray(theta, float)
    P = C0 + a[:, None] * T0 + centres[:, :1] * B0 + centres[:, 1:2] * N0
    n = np.cos(th)[:, None] * N0 - np.sin(th)[:, None] * T0
    return P[:, None, :] + rel[..., :1] * B0 + rel[..., 1:2] * n[:, None, :]


def tube_anneaux(nom, X):
    """Pièce fermée à partir d'anneaux 3D (K, N, 3), refermée par deux pôles."""
    K, N, _ = X.shape
    grille = np.concatenate([np.broadcast_to(X[0].mean(axis=0), (1, N, 3)), X,
                             np.broadcast_to(X[-1].mean(axis=0), (1, N, 3))], axis=0)
    idx, quads, tris, *_ = topologie_grille(K + 2, N)
    nb = int(idx[-1, 0]) + 1
    pts = np.empty((nb, 3))
    pts[idx.ravel()] = grille.reshape(-1, 3)
    quads, tris = np.asarray(quads), np.asarray(tris)
    tri = np.concatenate([tris, quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    if volume_signe(pts, tri) < 0:
        quads, tris = quads[:, ::-1].copy(), tris[:, ::-1].copy()
    piece = Piece(nom, pts, quads, tris)
    piece.calculer_normales()
    return piece


def tube(nom, axe, a, contours, abaissement=None):
    """Pièce fermée balayée le long de l'axe : contours (K, N, 2) aux abscisses a (K,)."""
    return tube_anneaux(nom, anneaux_axe(axe, a, contours, abaissement))


def fusionner(nom, pieces):
    pts, quads, tris, n = [], [], [], 0
    for p in pieces:
        pts.append(p.points)
        quads.append(p.quads + n)
        tris.append(p.triangles + n)
        n += len(p.points)
    piece = Piece(nom, np.concatenate(pts), np.concatenate(quads), np.concatenate(tris))
    piece.calculer_normales()
    return piece


# =========================================================================== sections
class _Coupe:
    """Organes d'une section de tige (a ≥ 0), côté droit (x > 0) pour le corps caverneux."""

    def __init__(self, phi, rext, an, cp):
        e = an.epaisseur_peau + an.epaisseur_buck
        self.rbuck = np.maximum(rext - an.epaisseur_peau, 0.05)
        rin = np.maximum(rext - e, 0.05)
        self.rin = rin
        # corps spongieux
        r_v = float(np.interp(np.pi, phi, rin))
        self.cs = np.array([0.0, -cp.decalage_spongieux])
        self.Rs = float(np.clip(min(cp.rayon_spongieux - e, r_v - cp.decalage_spongieux), 0.12, None))
        # vaisseaux dorsaux, dans le sillon entre les corps caverneux, sous le fascia de Buck
        r_d = float(np.interp(0.0, phi, rin, period=2 * np.pi))
        self.r_veine = float(np.clip(0.08 * r_d, 0.06, 0.16))
        self.c_veine = np.array([0.0, r_d - self.r_veine - 0.01])
        xa = 0.3 + self.r_veine
        self.r_art = 0.06
        self.c_art = np.array([xa, _hauteur(phi, rin, xa) - self.r_art - 0.01])
        # corps caverneux droit : il remplit la moitié dorsale de ρ_in, à côté de la cloison
        W2 = float(np.interp(np.pi / 2, phi, rin))
        xc = A = 0.5 * W2            # les deux albuginées se touchent : la cloison est commune
        haut = _hauteur(phi, rin, xc, True)
        bas = max(_hauteur(phi, rin, xc, False), self.cs[1])
        yc, B = 0.5 * (haut + bas), max(0.5 * (haut - bas), 0.1)
        # plus large que la demi-section : la face médiane est aplatie contre la cloison
        C = _superellipse((xc, yc), A * 1.2, B * 1.04)
        for _ in range(2):
            C = _borner(C, phi, rin)
            C[:, 0] = np.maximum(C[:, 0], 0.002)
            C = _repousser(C, self.cs, self.Rs + 0.03)
            C = _repousser(C, self.c_veine, self.r_veine + 0.02)
            C = _repousser(C, self.c_art, self.r_art + 0.02)
            C = _lisser(C)
        self.lobe = C
        self.centre = np.array([xc, yc])

    def lumiere(self, lobe, centre, an):
        """Contour intérieur de l'albuginée (tissu caverneux) : paroi épaisse en dorsal, fine en ventral."""
        d = lobe - centre
        n = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        t = an.albuginee_ventrale + (an.albuginee_dorsale - an.albuginee_ventrale) * (0.5 + 0.5 * d[:, 1] / n)
        C = centre + d * np.maximum(1.0 - t / n, 0.15)[:, None]
        # demi-cloison côté médian (le septum est de l'albuginée)
        C[:, 0] = np.maximum(C[:, 0], min(0.5 * an.cloison, 0.8 * centre[0]))
        return _lisser(C, 1)


def construire_anatomie(p, prof, axe, f=0.0) -> dict[str, Piece]:
    """Organes internes à l'état érigé (100 %), dans le repère de la surface."""
    an, cp = p.anatomie, p.coupe
    phi = prof.P[:, 0]
    Lg, L = prof.Lg, prof.L

    def rext(a):
        rho, _ = prof.coeur(np.asarray(a, float)[None, :], f)
        return rho

    def abaissement(a):
        if not p.gland.abaissement_apical:
            return np.zeros(len(a))
        return prof.abaissement(np.asarray(a, float)[None, :]).mean(axis=0)

    # ---------------------------------------------------------------- tige (a ≥ 0)
    a_d = prof.a_d
    a_tige = np.linspace(0.0, a_d, max(24, int(a_d / 0.12)))
    R = rext(a_tige)
    coupes = [_Coupe(phi, R[:, k], an, cp) for k in range(len(a_tige))]

    # extrémités distales des corps caverneux : pointes mousses sous le gland
    a_bout = prof.a_c0 + an.penetration_gland * Lg
    a_dist = a_d + (a_bout - a_d) * np.linspace(0.0, 1.0, 16)[1:]
    Rd = rext(a_dist)
    der = coupes[-1]
    lobes_dist, centres_dist = [], []
    for k, a in enumerate(a_dist):
        u = (a - a_d) / (a_bout - a_d)
        s = (1.0 - u**1.6) ** 0.6 if u < 1 else 0.0
        c = der.centre + np.array([-0.15, 0.1]) * u * der.centre[0]
        C = c + (der.lobe - der.centre) * max(s, 0.02)
        C = _borner(C, phi, np.maximum(Rd[:, k] - an.epaisseur_peau - an.epaisseur_buck, 0.05))
        C[:, 0] = np.maximum(C[:, 0], 0.002)
        lobes_dist.append(C)
        centres_dist.append(c)

    # racines : derrière la paroi pubienne, elles reculent puis descendent vers les branches
    # ischio-pubiennes en s'écartant ; le coude reste dans l'épaisseur du socle
    Lr = an.longueur_racines
    R_arc = 0.8 * p.socle.epaisseur if p.socle.present else 2.0
    u_r = np.linspace(1.0, 0.0, 26, endpoint=False)
    a_rac, chute, th_rac = arc_racine(Lr * u_r, R_arc)
    zero = coupes[0]
    rel_rac, cen_rac = [], []
    for u, ch in zip(u_r, chute):
        dx = (an.ecart_racines - zero.centre[0]) * F.rampe(u, 0.0, 1.0)
        cen_rac.append(zero.centre + np.array([dx, -ch]))
        s_ = (1.0 - 0.4 * u) * _arrondi_bout(u, 0.86)
        rel_rac.append((zero.lobe - zero.centre) * max(s_, 0.02))
    cen_rac, rel_rac = np.array(cen_rac), np.array(rel_rac)

    a_cav = np.concatenate([a_tige, a_dist])
    lobes = np.array([c.lobe for c in coupes] + lobes_dist)
    centres = np.array([c.centre for c in coupes] + centres_dist)
    lumieres = np.array([der.lumiere(L_, c, an) for L_, c in zip(lobes, centres)])
    lum_rac = np.array([der.lumiere(c + r, c, an) - c for r, c in zip(rel_rac, cen_rac)])
    ab_cav = abaissement(a_cav)

    def paire(nom, contours, rel):
        anneaux = []
        for signe in (1.0, -1.0):
            m = np.array([signe, 1.0])
            cont = contours * m
            r = rel * m
            if signe < 0:                 # miroir : on garde le sens de parcours
                cont, r = cont[:, ::-1], r[:, ::-1]
            X = np.concatenate([anneaux_racine(axe, a_rac, cen_rac * m, r, th_rac),
                                anneaux_axe(axe, a_cav, cont, ab_cav)])
            anneaux.append(tube_anneaux(nom, X))
        return fusionner(nom, anneaux)

    pieces = {"albuginee": paire("albuginee", lobes, rel_rac),
              "caverneux": paire("caverneux", lumieres, lum_rac)}

    # ---------------------------------------------------------------- fascia de Buck (gaine des trois corps)
    a_b = np.concatenate([[-0.6], a_tige[1:], a_dist[: len(a_dist) // 2]])
    Rb = rext(np.maximum(a_b, 0.0))
    cont_b = []
    for k, a in enumerate(a_b):
        rb = np.maximum(Rb[:, k] - an.epaisseur_peau, 0.05)
        if a < 0:
            rb = rb * 0.85
        cont_b.append(np.stack([rb * np.sin(phi), rb * np.cos(phi)], axis=1))
    pieces["buck"] = tube("buck", axe, a_b, np.array(cont_b), abaissement(a_b))

    # ---------------------------------------------------------------- corps spongieux et bulbe
    Lb = an.bulbe_longueur
    R_b = 0.6 * R_arc
    u_b = np.linspace(1.0, 0.0, 20, endpoint=False)
    a_bul, chute_b, th_b = arc_racine(Lb * u_b, R_b)
    Rs0 = coupes[0].Rs
    rel_b, cen_b = [], []
    for u, ch in zip(u_b, chute_b):
        r = (Rs0 + (an.bulbe_rayon - Rs0) * F.rampe(u, 0.0, 0.5)) * _arrondi_bout(u, 0.7)
        cen_b.append(np.array([0.0, -cp.decalage_spongieux - ch]))
        rel_b.append(_ellipse((0.0, 0.0), 1.1 * max(r, 0.02), max(r, 0.02)))
    cen_b, rel_b = np.array(cen_b), np.array(rel_b)
    cont_s, a_s = [], []
    for cpe, a in zip(coupes, a_tige):
        cont_s.append(_ellipse(cpe.cs, cpe.Rs, cpe.Rs))
        a_s.append(a)
    a_fin_s = min(prof.a_c0 + 0.25 * Lg, L - 0.2)
    for a in np.linspace(a_d, a_fin_s, 8)[1:]:
        cont_s.append(_ellipse(der.cs, der.Rs, der.Rs))
        a_s.append(a)
    a_s = np.array(a_s)
    pieces["spongieux"] = tube_anneaux("spongieux", np.concatenate([
        anneaux_racine(axe, a_bul, cen_b, rel_b, th_b),
        anneaux_axe(axe, a_s, np.array(cont_s), abaissement(a_s))]))

    # ---------------------------------------------------------------- gland (sous une peau fine)
    a_g0 = float(np.mean(prof.a_sortie))
    a_g = np.linspace(a_g0, L - 0.04, 60)
    Rg = np.maximum(rext(a_g) - 0.03, 0.0)
    Rg[:, -1] = np.minimum(Rg[:, -1], 0.05)
    cont_g = np.stack([Rg.T * np.sin(phi)[None, :], Rg.T * np.cos(phi)[None, :]], axis=2)
    ab_g = (prof.abaissement(a_g[None, :]) if p.gland.abaissement_apical else np.zeros_like(Rg))
    cont_g[:, :, 1] -= ab_g.T
    pieces["gland"] = tube("gland", axe, a_g, cont_g)

    # ---------------------------------------------------------------- urètre
    g = p.gland
    a_u = np.concatenate([a_tige, np.linspace(a_d, L - 0.02, 30)[1:]])
    cont_u = []
    for a in a_u:
        t = F.rampe(a, a_d, L)
        y = -cp.decalage_spongieux * (1.0 - t) - g.meat_decalage * t
        v = F.rampe(a, prof.s_c_ventral, L)
        A = 0.5 * an.uretre_largeur * (1.0 - v) + 0.5 * g.meat_largeur * v
        B = 0.035 * (1.0 - v) + 0.5 * max(g.meat_longueur, 0.1) * v
        cont_u.append(_ellipse((0.0, y), max(A, 0.02), max(B, 0.02), 32))
    # partie bulbaire : elle suit le bulbe, près de sa face dorsale, sur les trois quarts
    m_u = u_b <= 0.75
    rel_u = np.array([_ellipse((0.0, 0.0), 0.5 * an.uretre_largeur * max(_arrondi_bout(u / 0.75, 0.8), 0.05),
                               0.035, 32) for u in u_b[m_u]])
    cen_u = cen_b[m_u] + np.array([0.0, 0.0])
    decal = np.array([0.35 * an.bulbe_rayon * F.rampe(u, 0.1, 0.6) for u in u_b[m_u]])
    X_bu = anneaux_racine(axe, a_bul[m_u], cen_u, rel_u + np.stack([np.zeros_like(decal), decal], 1)[:, None, :],
                          th_b[m_u])
    pieces["uretre"] = tube_anneaux("uretre", np.concatenate([
        X_bu, anneaux_axe(axe, a_u, np.array(cont_u), abaissement(a_u))]))

    # ---------------------------------------------------------------- vaisseaux
    fin_v = max(prof.a_c0 - 0.4, 1.0)
    sel = a_tige <= fin_v
    a_v = np.concatenate([[-1.5], a_tige[sel]])
    cv = [coupes[0].c_veine] + [c.c_veine for c, s in zip(coupes, sel) if s]
    rv = [coupes[0].r_veine] + [c.r_veine for c, s in zip(coupes, sel) if s]
    pieces["veine_dorsale"] = tube("veine_dorsale", axe, a_v,
                                   np.array([_ellipse(c, r, r, 24) for c, r in zip(cv, rv)]))
    arteres = []
    for signe in (1.0, -1.0):
        ca = [coupes[0].c_art] + [c.c_art for c, s in zip(coupes, sel) if s]
        arteres.append(tube("arteres", axe, a_v, np.array(
            [_ellipse((signe * c[0], c[1]), 0.06, 0.06, 16) for c in ca])))
        # artère caverneuse : au centre de chaque corps caverneux, jusqu'aux deux tiers des pointes
        m = a_cav <= a_d + 0.6 * (a_bout - a_d)
        cc = centres[m] + np.array([-0.12, -0.05])   # légèrement médiale
        cc = cc * np.array([signe, 1.0])
        arteres.append(tube("arteres", axe, a_cav[m], np.array(
            [_ellipse(c, 0.05, 0.05, 16) for c in cc]), ab_cav[m]))
    pieces["arteres"] = fusionner("arteres", arteres)
    return pieces
