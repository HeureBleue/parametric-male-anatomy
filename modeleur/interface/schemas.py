"""Onglet « Schémas » : planches cotées qui expliquent les réglages.

Chaque planche est dessinée à partir des valeurs actuelles (elle suit les curseurs) dans un
repère en centimètres (x vers la droite, y vers le haut), puis mise à l'échelle de la fenêtre.
Les cotes portent la notation du réglage (h_d,p, R_c…) ou son repère (D-3) ; la cote du
réglage survolé dans le panneau des paramètres est mise en évidence, et un clic sur une cote
ou sur une ligne de la légende va au curseur correspondant.

Planches : A vue latérale, B vue du dessus, C coupe transversale, D gland de profil,
E dessous du gland et méat, F prépuce, G posture, H scrotum, I socle pubien, J anatomie.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel, QSplitter, QToolButton,
                               QToolTip, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import parametres as P
from ..i18n import tr

BLEU = QColor(125, 183, 240)
ORANGE = QColor(255, 170, 70)
GRIS = QColor(150, 155, 162)
PEAU = QColor(120, 92, 84)
PEAU_CLAIRE = QColor(150, 108, 100)
CONTOUR = QColor(215, 200, 192)


# =========================================================================== dessin (repère en cm)
@dataclass
class Forme:
    pts: np.ndarray
    style: str = "contour"          # contour, corps, gland, construction, axe, plan, organe, fin
    ferme: bool = False
    couleur: QColor | None = None


@dataclass
class Cote:
    cle: tuple[str, str]
    genre: str                      # lin, chemin, angle, repere
    pts: np.ndarray                 # points de la cote (repère en cm)
    ancre: np.ndarray               # point d'attache de l'étiquette
    decal: tuple = (0.0, 0.0)       # direction (écran : x droite, y haut) où poser l'étiquette
    ext: list = field(default_factory=list)    # lignes d'attache [(p, q)]


@dataclass
class Texte:
    p: np.ndarray
    texte: str
    couleur: QColor = field(default_factory=lambda: QColor(GRIS))
    taille: float = 8.0


class Dessin:
    def __init__(self):
        self.formes: list[Forme] = []
        self.cotes: list[Cote] = []
        self.textes: list[Texte] = []
        self.cadre = None               # (xmin, ymin, xmax, ymax) : zoom sur une partie du dessin

    # formes
    def trait(self, pts, style="contour", ferme=False, couleur=None):
        self.formes.append(Forme(np.asarray(pts, float).reshape(-1, 2), style, ferme, couleur))

    def cercle(self, c, r, style="construction", couleur=None, n=72):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        self.trait(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)], style, True, couleur)

    def ellipse(self, c, rx, ry, style="contour", couleur=None, angle=0.0, n=72):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        x, y = rx * np.cos(a), ry * np.sin(a)
        ca, sa = math.cos(angle), math.sin(angle)
        self.trait(np.c_[c[0] + ca * x - sa * y, c[1] + sa * x + ca * y], style, True, couleur)

    def texte(self, p, s, couleur=GRIS, taille=8.0):
        self.textes.append(Texte(np.asarray(p, float), tr(s), couleur, taille))

    # cotes
    def lin(self, cle, p1, p2, decal=0.0, cote_label=None):
        """Cote linéaire p1 → p2, déportée de `decal` cm perpendiculairement (à gauche de p1→p2)."""
        p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
        d = p2 - p1
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        q1, q2 = p1 + decal * n, p2 + decal * n
        ext = [(p1, q1), (p2, q2)] if abs(decal) > 1e-6 else []
        sens = n if decal >= 0 else -n
        self.cotes.append(Cote(cle, "lin", np.array([q1, q2]), (q1 + q2) / 2, tuple(sens), ext))

    def chemin(self, cle, pts, cote_sens=(0.0, -1.0)):
        pts = np.asarray(pts, float)
        self.cotes.append(Cote(cle, "chemin", pts, pts[len(pts) // 2], cote_sens))

    def angle(self, cle, c, r, a1, a2, cote_sens=None):
        """Cote d'angle de a1 à a2 (radians). Un angle presque nul est montré par un balayage
        d'exemple de 20° dans le sens positif, avec un rayon fantôme en pointillés."""
        if abs(a2 - a1) < math.radians(4):
            a2 = a1 + math.radians(20)
            self.trait([c, (c[0] + 1.25 * r * math.cos(a2), c[1] + 1.25 * r * math.sin(a2))], "construction")
        a = np.linspace(a1, a2, max(8, int(abs(a2 - a1) / 0.05)))
        pts = np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]
        am = (a1 + a2) / 2
        sens = cote_sens or (math.cos(am), math.sin(am))
        self.cotes.append(Cote(cle, "angle", pts, pts[len(pts) // 2], sens))

    def repere(self, cle, cible, pos):
        cible, pos = np.asarray(cible, float), np.asarray(pos, float)
        self.cotes.append(Cote(cle, "repere", np.array([cible, pos]), pos, (0.0, 0.0)))

    def agrandir(self, depuis, k):
        """Agrandit (facteur k, autour de l'origine) ce qui a été dessiné depuis `depuis`."""
        f0, c0, t0 = depuis
        for f in self.formes[f0:]:
            f.pts = f.pts * k
        for c in self.cotes[c0:]:
            c.pts, c.ancre = c.pts * k, c.ancre * k
            c.ext = [(p * k, q * k) for p, q in c.ext]
        for t in self.textes[t0:]:
            t.p = t.p * k

    def points(self):
        if self.cadre is not None:
            return np.array([self.cadre[:2], self.cadre[2:]], float)
        tous = [f.pts for f in self.formes] + [c.pts for c in self.cotes] + [t.p[None] for t in self.textes]
        return np.concatenate(tous) if tous else np.zeros((1, 2))


# =========================================================================== géométrie utile
def _lisse(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _arc(c, r, a1, a2, n=40):
    a = np.linspace(a1, a2, n)
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]


def _tangente_ext(c1, r1, c2, r2):
    """Tangente extérieure « haute » aux cercles (c1, r1) et (c2, r2) (c1 à gauche de c2)."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = c2 - c1
    L = max(np.linalg.norm(d), 1e-9)
    u = d / L
    v = np.array([-u[1], u[0]])
    cb = np.clip((r1 - r2) / L, -0.99, 0.99)
    nrm = u * cb + v * math.sqrt(1 - cb * cb)
    return c1 + r1 * nrm, c2 + r2 * nrm, nrm


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _ang(v):
    return math.atan2(v[1], v[0])


def _profil_gland(g, hdd, hvd, avec_sillon=True):
    """Contour latéral du gland dans le repère de la couronne (u le long de l'axe, depuis le
    sommet dorsal de la couronne ; v vers le dos). Renvoie le contour fermé et les points
    remarquables."""
    Rc, Ra, G = g.rayon_coronal, g.rayon_apical, max(g.longueur, 0.5)
    Ra = min(Ra, 0.95 * G)
    haut = hdd + g.saillie_couronne
    cc = np.array([min(Rc * 0.7, G * 0.3), haut - Rc])       # cercle coronal
    ca = np.array([G - Ra, -g.abaissement_apical])          # sphère apicale
    t1, t2, nrm = _tangente_ext(cc, Rc, ca, Ra)
    # dos : face arrière de la couronne, arrondi coronal, flanc dorsal (creux), sphère apicale
    arr = np.array([[-0.05, hdd - (g.profondeur_sillon if avec_sillon else 0)], [cc[0] - Rc, cc[1]]])
    a_c = _arc(cc, Rc, math.pi, _ang(t1 - cc), 20)
    flanc = np.linspace(t1, t2, 24)
    w = np.sin(np.linspace(0, np.pi, 24)) * g.creux_dorsal
    flanc = flanc - w[:, None] * nrm
    a0 = _ang(t2 - ca)
    ob = g.obliquite_couronne
    bas_v = -hvd * 0.92
    # dessous : de la pointe à la couronne ventrale (avancée de l'obliquité)
    cour_v = np.array([min(ob, G * 0.8), bas_v - 0.35 * g.saillie_couronne])
    # tangente basse menée de la couronne ventrale à la sphère apicale
    dv = cour_v - ca
    Ld = max(np.linalg.norm(dv), Ra * 1.001)
    a_fin = _ang(dv) + math.acos(min(Ra / Ld, 1.0))
    while a_fin > a0:
        a_fin -= 2 * math.pi
    a_a = _arc(ca, Ra, a0, a_fin, 40)
    pv = a_a[-1]
    dessous = np.linspace(pv, cour_v, 12)
    retour = np.array([[cour_v[0] - 0.1, bas_v + 0.05], [-0.05, bas_v + 0.05]])
    contour = np.concatenate([arr, a_c, flanc, a_a, dessous, retour])
    return contour, dict(cc=cc, ca=ca, haut=haut, t1=t1, t2=t2, nrm=nrm, cour_v=cour_v, Rc=Rc, Ra=Ra, G=G,
                         milieu_flanc=flanc[12])


class Lateral:
    """Vue latérale paramétrique (axe fléchi, plans de référence, épaisseurs, gland)."""

    def __init__(self, p):
        a, e, g = p.axe, p.epaisseurs, p.gland
        self.p = p
        self.Lp, self.Li, self.Lc = a.longueur_proximale, a.longueur_intermediaire, a.longueur_precoronale
        self.raccord = max(0.6, p.socle.rayon_raccord + 0.4)
        s_c = self.Lp + self.Li + self.Lc
        self.s_c = s_c
        s = np.arange(-self.raccord, s_c + 1e-6, 0.04)
        tp, td = math.radians(a.flexion_proximale), math.radians(a.flexion_distale)
        phi = tp * _lisse(s / self.Lp) + td * _lisse((s - self.Lp) / self.Li)
        ds = np.diff(s, prepend=s[0])
        x = np.cumsum(np.cos(phi) * ds)
        y = np.cumsum(np.sin(phi) * ds)
        x -= np.interp(0.0, s, x)
        y -= np.interp(0.0, s, y)
        self.s, self.phi, self.C = s, phi, np.c_[x, y]
        self.T = np.c_[np.cos(phi), np.sin(phi)]
        self.N = np.c_[-np.sin(phi), np.cos(phi)]
        plans = [0.0, self.Lp, self.Lp + self.Li]
        self.hd = np.interp(s, plans, [e.dorsale_proximale, e.dorsale_intermediaire, e.dorsale_distale])
        self.hv = np.interp(s, plans, [e.ventrale_proximale, e.ventrale_intermediaire, e.ventrale_distale])
        # sillon balano-préputial, juste derrière la couronne (côté dorsal)
        ls = max(g.largeur_sillon, 0.05)
        creux = g.profondeur_sillon * np.sin(np.pi * np.clip((s - (s_c - ls)) / ls, 0, 1)) ** 2
        self.dos = self.C + (self.hd - creux)[:, None] * self.N
        self.ventre = self.C - self.hv[:, None] * self.N
        # gland dans le repère de la couronne
        self.gl, self.info = _profil_gland(g, e.dorsale_distale, e.ventrale_distale)
        self.Pc, self.Tc, self.Nc = self.C[-1], self.T[-1], self.N[-1]

    def loc(self, uv):
        uv = np.atleast_2d(uv)
        return self.Pc + uv[:, :1] * self.Tc + uv[:, 1:2] * self.Nc

    def en(self, s_):
        i = int(np.clip(np.searchsorted(self.s, s_), 0, len(self.s) - 1))
        return self.C[i], self.T[i], self.N[i], self.hd[i], self.hv[i], self.phi[i]

    def dessiner(self, d: Dessin, plans=True):
        # paroi pubienne
        P0, T0, N0 = self.C[0], self.T[0], self.N[0]
        hmax = max(self.hd.max(), self.hv.max())
        d.trait([P0 + N0 * (hmax + 1.2), P0 - N0 * (hmax + 1.5)], "contour")
        d.trait([P0 + N0 * (hmax + 1.2) - T0 * 0.6, P0 - N0 * (hmax + 1.5) - T0 * 0.6], "fin")
        tige = np.concatenate([self.dos, self.ventre[::-1]])
        d.trait(tige, "corps", True)
        d.trait(self.loc(self.gl), "gland", True)
        d.trait(np.r_[self.C, self.loc([[self.info["G"], -self.p.gland.abaissement_apical * 0]])], "axe")
        if plans:
            for s_, nom in ((0.0, "prox."), (self.Lp, "inter."), (self.Lp + self.Li, "pré-cor.")):
                C, T, N, hd, hv, _ = self.en(s_)
                d.trait([C + N * (hd + 0.7), C - N * (hv + 0.7)], "plan")
                d.texte(C + N * (hd + 1.0), nom)


# =========================================================================== planches
def _planche_A(p, d: Dessin):
    L = Lateral(p)
    L.dessiner(d)
    hv_max = L.hv.max()
    # longueurs le long de l'axe, sous la face ventrale
    for (s0, s1), cle in (((0.0, L.Lp), ("axe", "longueur_proximale")),
                          ((L.Lp, L.Lp + L.Li), ("axe", "longueur_intermediaire")),
                          ((L.Lp + L.Li, L.s_c), ("axe", "longueur_precoronale"))):
        m = (L.s >= s0 - 1e-9) & (L.s <= s1 + 1e-9)
        d.chemin(cle, L.C[m] - L.N[m] * (hv_max + 1.1), tuple(-L.N[m][len(L.N[m]) // 2]))
    # épaisseurs dans chaque plan
    for s_, (kd, kv) in ((0.0, ("dorsale_proximale", "ventrale_proximale")),
                         (L.Lp, ("dorsale_intermediaire", "ventrale_intermediaire")),
                         (L.Lp + L.Li, ("dorsale_distale", "ventrale_distale"))):
        C, T, N, hd, hv, _ = L.en(s_)
        d.lin(("epaisseurs", kd), C, C + N * hd, -0.25)
        d.lin(("epaisseurs", kv), C, C - N * hv, 0.25)
    # angles de flexion
    for s0, s1, cle in ((0.0, L.Lp, "flexion_proximale"), (L.Lp, L.Lp + L.Li, "flexion_distale")):
        C1, T1, *_ = L.en(s1)
        a0, a1 = L.en(s0)[5], L.en(s1)[5]
        d.trait([C1, C1 + 2.6 * np.array([math.cos(a0), math.sin(a0)])], "construction")
        d.angle(("axe", cle), C1, 2.2, a0, a1)
    # gland : cercles de construction
    i = L.info
    cc, ca = L.loc(i["cc"])[0], L.loc(i["ca"])[0]
    d.cercle(cc, i["Rc"])
    d.cercle(ca, i["Ra"])
    phi_c = _ang(L.Tc)
    d.lin(("gland", "rayon_coronal"), cc, cc + i["Rc"] * np.array([math.cos(phi_c + 2.3), math.sin(phi_c + 2.3)]))
    d.lin(("gland", "rayon_apical"), ca, ca + i["Ra"] * np.array([math.cos(phi_c - 0.6), math.sin(phi_c - 0.6)]))
    d.texte(L.loc([[i["G"] * 0.45, -p.epaisseurs.ventrale_distale - 0.9]])[0], "gland")


def _planche_D(p, d: Dessin):
    L = Lateral(p)
    L.dessiner(d, plans=False)
    i, g = L.info, p.gland
    hdd, hvd = p.epaisseurs.dorsale_distale, p.epaisseurs.ventrale_distale
    cc, ca = L.loc(i["cc"])[0], L.loc(i["ca"])[0]
    d.cercle(cc, i["Rc"])
    d.cercle(ca, i["Ra"])
    phi = _ang(L.Tc)
    d.lin(("gland", "rayon_coronal"), cc, cc + i["Rc"] * np.array([math.cos(phi + 2.3), math.sin(phi + 2.3)]))
    d.lin(("gland", "rayon_apical"), ca, ca + i["Ra"] * np.array([math.cos(phi - 0.6), math.sin(phi - 0.6)]))
    # plan pré-coronal et L_c
    C2, T2, N2, hd2, hv2, _ = L.en(L.Lp + L.Li)
    d.trait([C2 + N2 * (hd2 + 0.5), C2 - N2 * (hv2 + 0.5)], "plan")
    m = L.s >= L.Lp + L.Li - 1e-9
    d.chemin(("axe", "longueur_precoronale"), L.C[m] - L.N[m] * (hvd + 0.9), tuple(-L.Nc))
    # longueur du gland, au-dessus
    y = i["haut"] + 1.0
    d.lin(("gland", "longueur"), L.loc([[0, y]])[0], L.loc([[i["G"], y]])[0], 0.0)
    d.trait(L.loc([[0, i["haut"]], [0, y + 0.15]]), "fin")
    d.trait(L.loc([[i["G"], 0], [i["G"], y + 0.15]]), "fin")
    # saillie de la couronne (au-dessus de la tige)
    u_s = i["cc"][0]
    d.trait(L.loc([[-1.6, hdd], [u_s + 0.5, hdd]]), "construction")
    d.lin(("gland", "saillie_couronne"), L.loc([[-0.25, hdd]])[0], L.loc([[-0.25, i["haut"]]])[0], 0.0)
    d.trait(L.loc([[-0.4, i["haut"]], [u_s, i["haut"]]]), "fin")
    # abaissement de la sphère apicale : de l'axe prolongé au centre
    d.trait(L.loc([[0, 0], [i["G"] + 0.4, 0]]), "axe")
    d.lin(("gland", "abaissement_apical"), L.loc([[i["ca"][0], 0]])[0], ca, 0.0)
    # creux dorsal
    d.repere(("gland", "creux_dorsal"), L.loc(i["milieu_flanc"])[0],
             L.loc(i["milieu_flanc"] + 0.55 * i["nrm"] + np.array([0.9, 0.0]))[0])
    # obliquité : avancée de la couronne côté ventral
    yv = -hvd - 0.55
    d.lin(("gland", "obliquite_couronne"), L.loc([[0, yv]])[0], L.loc([[i["cour_v"][0], yv]])[0], 0.0)
    d.trait(L.loc([[i["cour_v"][0], i["cour_v"][1]], [i["cour_v"][0], yv - 0.15]]), "fin")
    d.trait(L.loc([[0, -hvd], [0, yv - 0.15]]), "fin")
    # sillon
    ls = g.largeur_sillon
    d.lin(("gland", "largeur_sillon"), L.loc([[-ls, hdd + 0.45]])[0], L.loc([[0, hdd + 0.45]])[0], 0.0)
    d.repere(("gland", "profondeur_sillon"), L.loc([[-ls / 2, hdd - g.profondeur_sillon]])[0],
             L.loc([[-ls / 2 - 0.9, hdd - 0.9]])[0])
    # zoom sur le gland
    zone = np.concatenate([L.loc(L.gl), L.loc([[-max(ls, L.Lc) - 1.6, hdd + 1.2], [-max(ls, L.Lc) - 1.6, -hvd - 1.3],
                                               [i["G"] + 0.8, i["haut"] + 1.0]])])
    lo, hi = zone.min(axis=0), zone.max(axis=0)
    d.cadre = (lo[0] - 0.3, lo[1] - 0.3, hi[0] + 0.3, hi[1] + 0.3)


def _planche_B(p, d: Dessin):
    a, w, g = p.axe, p.largeurs, p.gland
    Lp, Li, Lc = a.longueur_proximale, a.longueur_intermediaire, a.longueur_precoronale
    sc = Lp + Li + Lc
    G = g.longueur
    s = np.linspace(-0.8, sc, 80)
    demi = np.interp(s, [0, Lp, Lp + Li], [w.proximale / 2, w.intermediaire / 2, w.distale / 2])
    tige = np.concatenate([np.c_[s, demi], np.c_[s[::-1], -demi[::-1]]])
    d.trait(tige, "corps", True)
    rg = w.distale / 2 * 1.04
    u = np.linspace(0, 1, 40)
    bord = rg * np.sqrt(np.clip(1 - u ** 2.2, 0, 1)) * (1 - 0.1 * u)
    gl = np.concatenate([np.c_[sc + G * u, bord], np.c_[sc + G * u[::-1], -bord[::-1]]])
    d.trait(gl, "gland", True)
    d.trait([[-0.8, 0], [sc + G + 0.3, 0]], "axe")
    d.trait([[-0.8, w.proximale / 2 + 2.0], [-0.8, -w.proximale / 2 - 2.0]], "contour")
    for x, cle, nom in ((0.0, "proximale", "prox."), (Lp, "intermediaire", "inter."),
                        (Lp + Li, "distale", "pré-cor.")):
        h = float(np.interp(x, [0, Lp, Lp + Li], [w.proximale, w.intermediaire, w.distale])) / 2
        d.trait([[x, h + 0.6], [x, -h - 0.6]], "plan")
        d.texte([x, h + 0.9], nom)
        d.lin(("largeurs", cle), [x, -h], [x, h], -0.3)
    d.texte([sc + G * 0.5, 0.35], "gland")
    d.texte([sc / 2, -w.proximale / 2 - 1.2], "vue du dessus (dos)")


def _section(p, n=120, flancs_seuls=False):
    """Contour de la coupe transversale (x latéral, y vers le dos) au plan proximal."""
    e, w, c = p.epaisseurs, p.largeurs, p.coupe
    a = w.proximale / 2
    hd, hv = e.dorsale_proximale, e.ventrale_proximale
    m = 2 + 2 * c.aplatissement_dorsal
    t = np.linspace(-1, 1, n)
    xd = a * t
    yd = hd * np.clip(1 - np.abs(t) ** m, 0, 1) ** (1 / m)
    yd -= c.sillon_dorsal * hd * np.exp(-0.5 * (xd / (0.12 * a)) ** 2)
    xv = a * t[::-1]
    yv = -hv * np.sqrt(np.clip(1 - t[::-1] ** 2, 0, 1))
    rs = c.rayon_spongieux
    for sgn in (-1, 1):
        yv += c.sillons_ventraux * hv * np.exp(-0.5 * ((xv - sgn * 1.15 * rs) / (0.1 * a)) ** 2)
    sp = -c.decalage_spongieux
    bosse = np.abs(xv) < rs
    yv[bosse] = np.minimum(yv[bosse], sp - np.sqrt(np.clip(rs ** 2 - xv[bosse] ** 2, 0, None)))
    yv -= p.details.raphe * np.exp(-0.5 * (xv / 0.08) ** 2)
    return np.concatenate([np.c_[xd, yd], np.c_[xv, yv]]), a, hd, hv


def _planche_C(p, d: Dessin):
    c = p.coupe
    sec, a, hd, hv = _section(p)
    d.trait(sec, "corps", True)
    # corps caverneux et spongieux (repères)
    rcav = min(a * 0.48, hd * 0.85)
    for sgn in (-1, 1):
        d.cercle((sgn * a * 0.47, hd * 0.1), rcav, "fin")
    sp = np.array([0.0, -c.decalage_spongieux])
    d.cercle(sp, c.rayon_spongieux, "construction")
    d.trait([[-a - 0.5, 0], [a + 0.5, 0]], "axe")
    d.trait([[0, -hv - 0.5], [0, hd + 0.5]], "axe")
    d.lin(("epaisseurs", "dorsale_proximale"), [a + 0.4, 0], [a + 0.4, hd], 0.0)
    d.lin(("epaisseurs", "ventrale_proximale"), [a + 0.4, 0], [a + 0.4, -hv], 0.0)
    d.trait([[0, hd], [a + 0.55, hd]], "fin")
    d.trait([[0, -hv], [a + 0.55, -hv]], "fin")
    d.lin(("largeurs", "proximale"), [-a, 0], [a, 0], -(hv + 0.9))
    d.lin(("coupe", "decalage_spongieux"), [-0.0, 0], sp, 0.0)
    d.lin(("coupe", "rayon_spongieux"), sp, sp + c.rayon_spongieux * np.array([math.cos(-0.5), math.sin(-0.5)]))
    k = len(sec) // 2
    d.repere(("coupe", "aplatissement_dorsal"), sec[int(k * 0.3)], sec[int(k * 0.3)] + [-1.0, 0.9])
    d.repere(("coupe", "sillon_dorsal"), [0, hd * (1 - c.sillon_dorsal)], [0.8, hd + 0.9])
    d.repere(("coupe", "sillons_ventraux"), [1.15 * c.rayon_spongieux, -hv * 0.8],
             [1.15 * c.rayon_spongieux + 1.2, -hv - 0.6])
    d.repere(("coupe", "arrondi_section"), sec[int(k * 0.05)], sec[int(k * 0.05)] + [-1.1, -0.3])
    d.repere(("details", "raphe"), [0, -hv - c.decalage_spongieux * 0], [-1.1, -hv - 0.8])
    d.texte([0, hd + 1.3], "dos")
    d.texte([0, -hv - 2.3], "ventre")


def _planche_E(p, d: Dessin):
    g, e, w = p.gland, p.epaisseurs, p.largeurs
    # --- face : le gland vu depuis la pointe
    rg = max(w.distale / 2, 1.0)
    d.cercle((0, 0), rg, "gland")
    d.cercle((0, 0), rg, "contour")
    cy = -g.meat_decalage
    lo, la = max(g.meat_longueur, 0.05), g.meat_largeur
    fente = np.c_[la / 2 * np.sin(np.linspace(0, 2 * np.pi, 40)), cy + lo / 2 * np.cos(np.linspace(0, 2 * np.pi, 40))]
    d.trait(fente, "contour", True, QColor(60, 30, 30))
    d.trait([[-rg - 0.3, 0], [rg + 0.3, 0]], "axe")
    d.lin(("gland", "meat_longueur"), [la / 2 + 0.35, cy - lo / 2], [la / 2 + 0.35, cy + lo / 2], 0.0)
    d.lin(("gland", "meat_largeur"), [-la / 2, cy + lo / 2 + 0.3], [la / 2, cy + lo / 2 + 0.3], 0.0)
    d.lin(("gland", "meat_decalage"), [-0.6, 0], [-0.6, cy], 0.0)
    d.repere(("gland", "meat_profondeur"), [0, cy - lo / 4], [-1.4, -rg - 0.3])
    d.texte([0, rg + 0.5], "face (depuis la pointe)")
    d.texte([0, -rg - 1.1], "ventre")
    # --- dessous : face ventrale du gland (x vers la pointe, y latéral)
    x0 = rg + 3.0
    G = g.longueur
    u = np.linspace(0, 1, 50)
    demi = rg * np.sqrt(np.clip(1 - u ** 2.2, 0, 1))
    gl = np.concatenate([np.c_[x0 + G * u, demi], np.c_[x0 + G * u[::-1], -demi[::-1]]])
    d.trait(np.c_[[x0 - 2.5, x0, x0, x0 - 2.5], [rg * 0.92, rg * 0.92, -rg * 0.92, -rg * 0.92]], "corps", True)
    d.trait(gl, "gland", True)
    # bord de la couronne : avance vers la ligne médiane, encoche en V
    ob = min(g.obliquite_couronne, G * 0.6)
    yb = np.linspace(-rg, rg, 41)
    xb = x0 + ob * (1 - (yb / rg) ** 2) * 0.6
    demi_ang = math.radians(g.largeur_encoche) / 2
    ye = rg * math.sin(min(demi_ang, 1.4))
    xa = x0 + ob * 0.6 + g.encoche_frein
    hors = np.abs(yb) >= ye
    d.trait(np.c_[xb[hors & (yb < 0)], yb[hors & (yb < 0)]], "contour")
    d.trait(np.c_[xb[hors & (yb > 0)], yb[hors & (yb > 0)]], "contour")
    xe = x0 + ob * (1 - (ye / rg) ** 2) * 0.6
    # V jusqu'au méat (zone du frein en retrait)
    xm = x0 + G - 0.15 - max(g.meat_decalage, 0) * 0.3
    if g.v_frein > 0:
        zone = np.array([[xe, -ye], [xm, 0], [xe, ye]])
        d.trait(zone, "organe", True, QColor(95, 70, 66))
        d.trait([[xe, -ye], [xm, 0]], "contour")
        d.trait([[xe, ye], [xm, 0]], "contour")
    d.trait([[xe, -ye], [xa, 0], [xe, ye]], "contour", couleur=QColor(255, 235, 220))
    d.trait([[xm - g.meat_longueur * 0.5, 0], [xm, 0]], "contour", couleur=QColor(60, 30, 30))
    d.trait([[x0 - 2.5, 0], [xa, 0]], "fin")
    d.lin(("gland", "encoche_frein"), [xe, -rg - 0.35], [xa, -rg - 0.35], 0.0)
    d.trait([[xa, 0], [xa, -rg - 0.5]], "fin")
    d.trait([[xe, -ye], [xe, -rg - 0.5]], "fin")
    d.angle(("gland", "largeur_encoche"), (xa, 0), 0.9, math.pi - math.atan2(ye, xa - xe),
            math.pi + math.atan2(ye, xa - xe), (-1, 0))
    d.repere(("gland", "v_frein"), [(xe + xm) / 2 + 0.3, 0.05], [(xe + xm) / 2 + 0.5, rg + 0.4])
    d.repere(("gland", "frein"), [x0 - 0.6, 0], [x0 - 1.6, rg + 0.4])
    d.texte([x0 + G / 2, -rg - 1.1], "dessous (face ventrale)")


def _planche_F(p, d: Dessin):
    g, e, pr = p.gland, p.epaisseurs, p.prepuce
    hd, hv = e.dorsale_distale, e.ventrale_distale
    ep = pr.epaisseur

    def base(x0):
        d.trait(np.c_[[x0 - 4, x0, x0, x0 - 4], [hd, hd, -hv, -hv]], "corps", True)
        gl, i = _profil_gland(g, hd, hv, avec_sillon=False)
        d.trait(gl + [x0, 0], "gland", True)
        d.trait([[x0 - 4, 0], [x0 + i["G"] + 0.3, 0]], "axe")
        return i

    # --- couvrant (illustration : gland entièrement couvert)
    i = base(0.0)
    G, haut = i["G"], i["haut"]
    cov = 1.0
    xf = -0.2 + (G + pr.debord + 0.2) * cov                # bout du prépuce
    ht = max(haut, hd) + ep
    hb = hv + ep
    xs = np.linspace(-4, xf, 60)
    k = np.clip((xs - (xf - 1.6)) / 1.6, 0, 1)
    fb = (1 - k ** pr.forme_bout) ** (1 / pr.forme_bout)
    yo = np.where(xs < 0, hd + ep, ht) * np.maximum(fb, 0.08)
    yb = -np.where(xs < 0, hv + ep, hb) * np.maximum(fb, 0.08)
    d.trait(np.concatenate([np.c_[xs, yo], np.c_[xs[::-1], yb[::-1]]]), "organe", True, QColor(150, 115, 105, 170))
    d.trait(np.c_[xs, yo], "contour")
    d.trait(np.c_[xs, yb], "contour")
    d.lin(("prepuce", "epaisseur"), [-2.5, hd], [-2.5, hd + ep], 0.0)
    d.lin(("prepuce", "debord"), [G, -hb - 0.5], [max(xf, G + 0.01), -hb - 0.5], 0.0)
    d.trait([[G, 0], [G, -hb - 0.65]], "fin")
    d.trait([[xf, 0], [xf, -hb - 0.65]], "fin")
    d.repere(("prepuce", "orifice"), [xf, 0], [xf + 0.9, 0.9])
    d.repere(("prepuce", "forme_bout"), [xf - 0.5, yo[-8]], [xf + 0.4, ht + 0.9])
    d.lin(("prepuce", "couverture"), [0, ht + 0.6], [G, ht + 0.6], 0.0)
    d.trait([[0, hd], [0, ht + 0.75]], "fin")
    d.trait([[G, 0], [G, ht + 0.75]], "fin")
    d.texte([-2, -hb - 1.4], "couvrant (couverture 1 : tout le gland)")
    # --- rétracté
    x0 = G + pr.debord + 8.0
    i = base(x0)
    xr = x0 - 0.3 - pr.recul
    for sgn, h in ((1, hd), (-1, hv)):
        bour = np.c_[xr + np.linspace(-0.9, 0.2, 20),
                     sgn * (h + ep * 0.6 + pr.pli * np.sin(np.linspace(0, np.pi, 20)))]
        d.trait(bour, "contour")
    d.lin(("prepuce", "pli"), [xr - 0.35, hd + ep * 0.6], [xr - 0.35, hd + ep * 0.6 + pr.pli], -0.4)
    d.lin(("prepuce", "recul"), [xr, hd + 1.3], [x0, hd + 1.3], 0.0)
    d.trait([[x0, i["haut"]], [x0, hd + 1.45]], "fin")
    d.trait([[xr, hd + 0.3], [xr, hd + 1.45]], "fin")
    d.repere(("prepuce", "pans_frein"), [xr + 0.2, -hv - ep * 0.6], [xr + 1.4, -hv - 1.2])
    d.repere(("prepuce", "relief_bord"), [xr - 0.3, hd + ep * 0.6 + pr.pli], [xr - 1.8, hd + 1.6])
    d.texte([x0 - 1.5, -hv - 1.6], "rétracté")


def _planche_G(p, d: Dessin):
    po = p.posture
    L = p.axe.longueur_proximale + p.axe.longueur_intermediaire + p.axe.longueur_precoronale + p.gland.longueur
    # --- de côté : élévation établie sur la longueur de redressement
    el, rr = math.radians(po.elevation), po.raccord_elevation
    s = np.linspace(0, L, 120)
    phi = el * _lisse(s / rr)
    pts = np.c_[np.cumsum(np.cos(phi)) * (s[1] - s[0]), np.cumsum(np.sin(phi)) * (s[1] - s[0])]
    d.trait([[0, -4], [0, 5]], "contour")
    d.trait([[0, 0], [L * 0.75, 0]], "construction")
    d.trait(np.r_[[[0, 0]], pts], "axe")
    d.trait(np.r_[[[0, 0]], pts] + np.c_[-np.sin(np.r_[0, phi]), np.cos(np.r_[0, phi])] * 1.4, "contour")
    d.trait(np.r_[[[0, 0]], pts] - np.c_[-np.sin(np.r_[0, phi]), np.cos(np.r_[0, phi])] * 1.7, "contour")
    k = int(np.searchsorted(s, rr))
    k = min(k, len(s) - 1)
    d.chemin(("posture", "raccord_elevation"), pts[:k + 1] - np.c_[-np.sin(phi[:k + 1]), np.cos(phi[:k + 1])] * 2.4,
             (0, -1))
    c = pts[k]
    d.trait([c, c + [3.6, 0]], "construction")
    d.angle(("posture", "elevation"), c, 3.0, 0.0, el)
    d.texte([L * 0.35, -3.6], "de côté")
    d.texte([-0.6, 4.6], "pubis")
    # --- de dessus : orientation latérale, courbure latérale
    x0 = L + 5.0
    az, cl = math.radians(po.azimut), math.radians(po.courbure_laterale)
    pos, et = po.position_courbure_laterale, max(po.etendue_courbure_laterale, 0.05)
    phi = az + cl * _lisse((s / L - (pos - et / 2)) / et)
    pts = np.c_[x0 + np.cumsum(np.cos(phi)) * (s[1] - s[0]), np.cumsum(np.sin(phi)) * (s[1] - s[0])]
    d.trait([[x0, -4.5], [x0, 4.5]], "contour")
    d.trait([[x0, 0], [x0 + 2.5, 0]], "construction")
    d.trait(np.r_[[[x0, 0]], pts], "axe")
    for sg in (1, -1):
        d.trait(np.r_[[[x0, 0]], pts] + sg * np.c_[-np.sin(np.r_[az, phi]), np.cos(np.r_[az, phi])] * 1.9, "contour")
    d.angle(("posture", "azimut"), (x0, 0), 3.2, 0.0, az)
    i0 = int(np.clip(np.searchsorted(s / L, pos - et / 2), 0, len(s) - 1))
    i1 = int(np.clip(np.searchsorted(s / L, pos + et / 2), 0, len(s) - 1))
    im = int(np.clip(np.searchsorted(s / L, pos), 0, len(s) - 1))
    d.chemin(("posture", "etendue_courbure_laterale"),
             pts[i0:i1 + 1] - np.c_[-np.sin(phi[i0:i1 + 1]), np.cos(phi[i0:i1 + 1])] * 2.6, (0, -1))
    d.chemin(("posture", "position_courbure_laterale"),
             np.r_[[[x0, 0]], pts[:im + 1]] + np.c_[-np.sin(np.r_[az, phi[:im + 1]]),
                                                     np.cos(np.r_[az, phi[:im + 1]])] * 2.6, (0, 1))
    c = pts[i1]
    a0 = phi[i0]
    d.trait([c, c + 3.6 * np.array([math.cos(a0), math.sin(a0)])], "construction")
    d.angle(("posture", "courbure_laterale"), c, 3.0, a0, phi[i1])
    d.texte([x0 + L * 0.45, -4.3], "de dessus")
    # --- torsion : coupe vue depuis la pointe
    x1 = x0 + L + 4.5
    tor = math.radians(po.torsion)
    d.ellipse((x1, 0), 1.7, 1.25, "construction")
    d.ellipse((x1, 0), 1.7, 1.25, "corps", angle=tor)
    d.trait([[x1, 0], [x1 + 2.2 * math.cos(math.pi / 2 + tor), 2.2 * math.sin(math.pi / 2 + tor)]], "contour")
    d.trait([[x1, 0], [x1, 2.2]], "construction")
    d.angle(("posture", "torsion"), (x1, 0), 2.0, math.pi / 2, math.pi / 2 + tor)
    d.texte([x1, -2.2], "torsion (vue de la pointe)")


def _planche_H(p, d: Dessin):
    sc, w = p.scrotum, p.largeurs
    W, H, D = sc.largeur, sc.hauteur, sc.profondeur
    tl, td = sc.testicule_longueur, sc.testicule_diametre
    ab = sc.abaissement
    # --- de face
    rv = w.proximale / 2
    d.cercle((0, 0), rv, "corps")
    haut = -rv * 0.6 - ab * 0.3
    t = np.linspace(0, 2 * np.pi, 120)
    cy = haut - H / 2
    x = W / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8
    y = cy + H / 2 * np.sin(t)
    col = 1 - sc.col * np.clip((y - (cy + H * 0.15)) / (H * 0.35), 0, 1)
    sac = np.c_[x * col, y]
    d.trait(sac, "corps", True)
    ex = sc.ecartement * W / 4 + td / 4
    for sgn, dy in ((1, -sc.asymetrie / 2), (-1, sc.asymetrie / 2)):    # gauche du sujet = droite de l'image
        d.ellipse((sgn * ex, cy - 0.2 * H * sc.relachement + dy), td / 2, tl / 2, "organe",
                  QColor(170, 140, 150, 110))
    yg, yd_ = cy - 0.2 * H * sc.relachement - sc.asymetrie / 2, cy - 0.2 * H * sc.relachement + sc.asymetrie / 2
    d.trait([[0, haut], [0, cy - H / 2]], "construction")
    d.lin(("scrotum", "largeur"), [-W / 2, cy - H / 2 - 0.6], [W / 2, cy - H / 2 - 0.6], 0.0)
    d.lin(("scrotum", "hauteur"), [-W / 2 - 0.7, cy + H / 2], [-W / 2 - 0.7, cy - H / 2], 0.0)
    d.lin(("scrotum", "testicule_longueur"), [ex + td / 2 + 0.3, yg - tl / 2], [ex + td / 2 + 0.3, yg + tl / 2], 0.0)
    d.lin(("scrotum", "testicule_diametre"), [ex - td / 2, yg + tl / 2 + 0.35], [ex + td / 2, yg + tl / 2 + 0.35])
    d.lin(("scrotum", "ecartement"), [-ex, yd_], [ex, yg], 0.0)
    d.lin(("scrotum", "asymetrie"), [ex + td / 2 + 1.1, yd_], [ex + td / 2 + 1.1, yg], 0.0)
    d.trait([[-ex, yd_], [ex + td / 2 + 1.25, yd_]], "fin")
    d.lin(("scrotum", "epaisseur_tissu"), [-ex, yd_ - tl / 2], [-ex, cy - H / 2 + 0.02], 0.0)
    d.repere(("scrotum", "col"), [W / 2 * (1 - sc.col) * 0.95, cy + H * 0.45], [W / 2 + 0.6, cy + H / 2 + 0.6])
    d.repere(("scrotum", "sillon"), [0, cy - H * 0.3], [-W / 2 + 0.3, cy - H / 2 - 1.6])
    d.repere(("scrotum", "relachement"), [ex, yg - tl / 2], [W / 2 + 0.5, cy - H / 2 - 1.4])
    d.texte([0, rv + 0.6], "de face")
    # --- de côté
    x0 = W / 2 + 6.0
    d.trait([[x0, 4.0], [x0, cy - H / 2 - 1.0]], "contour")
    d.trait(np.c_[[x0, x0 + 7, x0 + 7, x0], [rv, rv, -rv, -rv]], "corps", True)
    av = sc.avancee
    cxs = x0 + D / 2 + max(av, -D / 2 + 0.3)
    sac2 = np.c_[cxs + D / 2 * np.cos(t), cy + H / 2 * np.sin(t)]
    sac2[:, 1] = np.minimum(sac2[:, 1], -rv + 0.05)
    d.trait(sac2, "corps", True)
    d.lin(("scrotum", "profondeur"), [cxs - D / 2, cy - H / 2 - 0.6], [cxs + D / 2, cy - H / 2 - 0.6], 0.0)
    d.lin(("scrotum", "avancee"), [x0, cy + 0.0], [cxs - D / 2 + 0.001 + max(0, 0), cy], 0.0)
    d.lin(("scrotum", "attache_verge"), [x0, -rv - 0.25], [x0 + sc.attache_verge, -rv - 0.25], 0.0)
    d.trait([[x0 - 0.6, -rv], [x0 + 0.2, -rv]], "fin")
    d.lin(("scrotum", "abaissement"), [cxs + D / 2 + 0.6, -rv], [cxs + D / 2 + 0.6, -rv - ab], 0.0)
    d.texte([x0 + 3.5, rv + 0.6], "de côté")


def _planche_I(p, d: Dessin):
    so = p.socle
    dl, hh, hb, ar = so.demi_largeur, so.hauteur_haut, so.hauteur_bas, so.arrondi
    # --- de face : contour arrondi
    r = min(ar, dl * 0.9, (hh + hb) / 2 * 0.9)
    coins = [((dl - r, hh - r), 0), ((-dl + r, hh - r), math.pi / 2), ((-dl + r, -hb + r), math.pi),
             ((dl - r, -hb + r), 3 * math.pi / 2)]
    cont = np.concatenate([_arc(c, r, a, a + math.pi / 2, 12) for c, a in coins])
    d.trait(cont, "corps", True)
    d.cercle((0, 0), p.largeurs.proximale / 2, "gland")
    d.lin(("socle", "demi_largeur"), [0, hh + 0.6], [dl, hh + 0.6], 0.0)
    d.lin(("socle", "hauteur_haut"), [-dl - 0.6, 0], [-dl - 0.6, hh], 0.0)
    d.lin(("socle", "hauteur_bas"), [-dl - 0.6, 0], [-dl - 0.6, -hb], 0.0)
    d.trait([[-dl - 0.8, 0], [0, 0]], "fin")
    d.repere(("socle", "arrondi"), [dl - r * 0.3, hh - r * 0.3], [dl + 1.0, hh + 1.0])
    # entrejambe : l'espace entre les cuisses recule, les plis de l'aine le bordent
    ec, rv0 = min(so.ecart_cuisses, dl - 0.3), p.largeurs.proximale / 2
    for sg in (1, -1):
        d.trait([[sg * ec, -rv0 - 0.4], [sg * ec, -hb + 0.3]], "construction")
    d.lin(("socle", "ecart_cuisses"), [0, -hb + 0.6], [ec, -hb + 0.6], 0.0)
    d.repere(("socle", "pli_aine"), [-ec, -rv0 - 1.5], [-dl - 1.2, -hb - 0.6])
    d.texte([0, -hb - 1.5], "de face")
    # --- de côté : paroi bombée, épaisseur, raccord, coussinet
    x0 = dl + 7.0 + so.epaisseur
    y = np.linspace(-hb, hh, 60)
    front = x0 - so.bombement * (y / max(hh, hb)) ** 2
    d.trait(np.concatenate([np.c_[front, y], [[x0 - so.epaisseur - so.bombement, hh],
                                              [x0 - so.epaisseur - so.bombement, -hb]]]), "corps", True)
    d.trait(np.c_[front - so.coussinet, y], "construction")
    # milieu de l'entrejambe : le périnée recule sous la racine
    t = np.clip(-y / max(hb, 1.0), 0, 1)
    d.trait(np.c_[front - so.recul_perinee * t * t * (2 - t), y], "construction")
    d.lin(("socle", "recul_perinee"), [front[0] - so.recul_perinee, -hb - 1.2], [front[0], -hb - 1.2], 0.0)
    rv = p.largeurs.proximale / 2
    rr = so.rayon_raccord
    d.trait(np.c_[[x0 + rr, x0 + 6, x0 + 6, x0 + rr], [rv, rv, -rv, -rv]], "corps", True)
    if rr > 0.02:
        for sg in (1, -1):
            d.trait(_arc((x0 + rr, sg * (rv + rr)), rr, -sg * math.pi / 2, -sg * math.pi, 12), "contour")
        d.cercle((x0 + rr, rv + rr), rr, "construction")
        d.lin(("socle", "rayon_raccord"), (x0 + rr, rv + rr), (x0 + rr + rr * 0.7, rv + rr + rr * 0.7))
    d.lin(("socle", "epaisseur"), [x0 - so.epaisseur, -hb - 0.6], [x0, -hb - 0.6], 0.0)
    d.lin(("socle", "bombement"), [x0 - so.bombement, hh + 0.6], [x0, hh + 0.6], 0.0)
    d.trait([[x0, -hb], [x0, hh + 0.75]], "construction")
    d.lin(("socle", "coussinet"), [front[45] - so.coussinet, y[45]], [front[45], y[45]], 0.0)
    d.texte([x0 + 1.5, -hb - 1.5], "de côté (os : pointillés)")


def _planche_J(p, d: Dessin):
    an = p.anatomie
    n0 = (len(d.formes), len(d.cotes), len(d.textes))
    _coupe_J(p, d)
    d.agrandir(n0, 2.0)
    _cote_J(p, d, _section(p)[1] * 2.0)


def _coupe_J(p, d: Dessin):
    an = p.anatomie
    sec, a, hd, hv = _section(p)
    d.trait(sec, "corps", True)
    # couches : peau + dartos, fascia de Buck (décalages vers l'intérieur, approchés)
    centre = np.array([0.0, (hd - hv) / 2 * 0.3])
    for e_, coul in ((an.epaisseur_peau, QColor(170, 130, 120)), (an.epaisseur_peau + an.epaisseur_buck,
                                                                  QColor(210, 210, 190))):
        v = sec - centre
        n = np.linalg.norm(v, axis=1, keepdims=True)
        d.trait(sec - v / np.maximum(n, 1e-9) * e_, "contour", True, coul)
    rcav = min(a * 0.45, hd * 0.75)
    for sgn in (-1, 1):
        cc = (sgn * (rcav + an.cloison / 2), hd * 0.05)
        d.cercle(cc, rcav, "organe", QColor(150, 60, 60))
        d.cercle(cc, rcav - an.albuginee_dorsale, "construction")
    sp = np.array([0.0, -p.coupe.decalage_spongieux])
    d.cercle(sp, p.coupe.rayon_spongieux, "organe", QColor(190, 90, 110))
    d.trait([[sp[0] - an.uretre_largeur / 2, sp[1]], [sp[0] + an.uretre_largeur / 2, sp[1]]], "contour",
            couleur=QColor(240, 220, 120))
    k = len(sec) // 2
    d.repere(("anatomie", "epaisseur_peau"), sec[int(k * 0.2)], sec[int(k * 0.2)] + [-1.2, 0.8])
    d.repere(("anatomie", "epaisseur_buck"), sec[int(k * 0.8)] * 0.95, sec[int(k * 0.8)] + [1.2, 0.8])
    d.lin(("anatomie", "albuginee_dorsale"), [rcav + an.cloison / 2, hd * 0.05 + rcav - an.albuginee_dorsale],
          [rcav + an.cloison / 2, hd * 0.05 + rcav], 0.0)
    d.repere(("anatomie", "albuginee_ventrale"), [rcav * 0.6, hd * 0.05 - rcav * 0.9], [a + 0.6, -hv * 0.5])
    d.lin(("anatomie", "cloison"), [-an.cloison / 2, hd * 0.05], [an.cloison / 2, hd * 0.05], 0.0)
    d.lin(("anatomie", "uretre_largeur"), [-an.uretre_largeur / 2, sp[1] - 0.25],
          [an.uretre_largeur / 2, sp[1] - 0.25], 0.0)
    d.texte([0, hd + 0.8], "coupe (dos en haut, ×2)")


def _cote_J(p, d: Dessin, a):
    an = p.anatomie
    # --- de côté : racines, bulbe, pointes dans le gland
    x0 = a + 2.5 + max(an.longueur_racines, an.bulbe_longueur + 0.8)
    Lv = p.axe.longueur_proximale + p.axe.longueur_intermediaire + p.axe.longueur_precoronale
    G = p.gland.longueur
    d.trait([[x0, 4], [x0, -6]], "contour")
    d.trait(np.c_[[x0, x0 + Lv, x0 + Lv, x0], [1.2, 1.2, -1.6, -1.6]], "corps", True)
    gl, _ = _profil_gland(p.gland, 1.2, 1.6, avec_sillon=False)
    gl = gl * [1, 1]
    d.trait(gl + [x0 + Lv, 0], "gland", True)
    pen = an.penetration_gland * G
    d.trait(np.c_[[x0 - an.longueur_racines, x0 + Lv + pen, x0 + Lv + pen, x0 - an.longueur_racines],
                  [0.9, 0.9, 0.0, -0.3]], "organe", True, QColor(150, 60, 60, 200))
    bx, br = x0 - an.bulbe_longueur / 2 - 0.3, an.bulbe_rayon
    d.ellipse((bx, -1.6 - br * 0.4), an.bulbe_longueur / 2, br, "organe", QColor(190, 90, 110, 200))
    d.lin(("anatomie", "penetration_gland"), [x0 + Lv, 1.9], [x0 + Lv + pen, 1.9], 0.0)
    d.lin(("anatomie", "longueur_racines"), [x0 - an.longueur_racines, 2.0], [x0, 2.0], 0.0)
    d.lin(("anatomie", "bulbe_longueur"), [bx - an.bulbe_longueur / 2, -3.4 - br], [bx + an.bulbe_longueur / 2,
                                                                                    -3.4 - br], 0.0)
    d.lin(("anatomie", "bulbe_rayon"), [bx, -1.6 - br * 0.4], [bx, -1.6 - br * 1.4], 0.0)
    d.repere(("anatomie", "ecart_racines"), [x0 - an.longueur_racines + 0.3, 0.5], [x0 - an.longueur_racines - 0.5,
                                                                                    3.2])
    d.texte([x0 + Lv / 2, -2.6], "de côté (pubis à gauche)")


@dataclass
class Planche:
    code: str
    titre: str
    explication: str
    dessiner: object
    cles: list


def _cles_cote(lettre):
    return [(g, m["nom"]) for g in P.GROUPES for m in P.definitions(g)
            if str(m.get("cote", "")).startswith(lettre + "-")]


PLANCHES = [
    Planche("A", "A · Vue latérale de la tige",
            "Axe longitudinal fléchi, trois plans de référence perpendiculaires à l'axe, épaisseurs mesurées "
            "de l'axe à la surface dans chaque plan.", _planche_A, _cles_cote("A")),
    Planche("B", "B · Vue du dessus", "Largeurs totales dans les trois plans de référence.", _planche_B,
            _cles_cote("B")),
    Planche("C", "C · Coupe transversale", "Section au plan proximal, vue depuis la pointe : épaisseurs, "
            "largeur, corps spongieux et reliefs de surface.", _planche_C, _cles_cote("C")
            + [("epaisseurs", "dorsale_proximale"), ("epaisseurs", "ventrale_proximale"), ("largeurs", "proximale")]),
    Planche("D", "D · Gland de profil", "Couronne, sphère apicale, sillon balano-préputial.", _planche_D,
            [("axe", "longueur_precoronale"), ("gland", "rayon_coronal"), ("gland", "rayon_apical")]
            + _cles_cote("D")),
    Planche("E", "E · Dessous du gland et méat", "À gauche, le gland vu depuis la pointe ; à droite, sa face "
            "ventrale : encoche en V de la couronne, V qui converge jusqu'au méat, frein.", _planche_E,
            _cles_cote("E")),
    Planche("F", "F · Prépuce", "Prépuce couvrant (à gauche) et rétracté (à droite).", _planche_F, _cles_cote("F")),
    Planche("G", "G · Posture", "Élévation vue de côté, orientation et courbure latérales vues de dessus, torsion.",
            _planche_G, _cles_cote("G")),
    Planche("H", "H · Scrotum", "Sac et testicules de face (gauche du sujet à droite de l'image) et de côté.",
            _planche_H, _cles_cote("H")),
    Planche("I", "I · Socle pubien", "Paroi pubienne de face et de côté ; os en pointillés.", _planche_I,
            _cles_cote("I")),
    Planche("J", "J · Anatomie interne", "Enveloppes, corps caverneux et spongieux en coupe ; racines, bulbe et "
            "pointes des corps caverneux de côté.", _planche_J, _cles_cote("J")),
]


def planche_de(cle):
    """Première planche qui cote ce réglage (celle de sa lettre de repère en priorité)."""
    cote = str(P.definition(*cle).get("cote", ""))
    for pl in PLANCHES:
        if cote.startswith(pl.code + "-") and cle in pl.cles:
            return pl
    for pl in PLANCHES:
        if cle in pl.cles:
            return pl
    return None


def etiquette(cle):
    """(symbole, indice) de la cote : notation du schéma, sinon repère (« D-3 » → (« D3 », « »))."""
    m = P.definition(*cle)
    n = m.get("notation")
    if n:
        return n[0], n[1]
    return str(m.get("cote", "?")).replace("-", ""), ""


def dessiner_planche(planche, params) -> Dessin:
    d = Dessin()
    planche.dessiner(params, d)
    return d


# =========================================================================== affichage
class Toile(QWidget):
    """Planche à l'échelle de la fenêtre ; survol et clic sur les étiquettes des cotes."""
    choisi = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(260, 220)
        self.dessin: Dessin | None = None
        self.cles_planche: list = []
        self.actif = None
        self._sous_souris = None
        self._boites: list[tuple[QRectF, tuple]] = []

    def definir(self, dessin, cles):
        self.dessin, self.cles_planche = dessin, cles
        self.update()

    def surligner(self, cle):
        self.actif = cle
        self.update()

    # ---------------------------------------------------------------- transformation
    def _transfo(self):
        pts = self.dessin.points()
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        marge = 34.0
        w, h = max(self.width() - 2 * marge, 10), max(self.height() - 2 * marge, 10)
        taille = np.maximum(hi - lo, 1e-3)
        k = min(w / taille[0], h / taille[1])
        ox = marge + (w - k * taille[0]) / 2 - k * lo[0]
        oy = marge + (h - k * taille[1]) / 2 + k * hi[1]
        return k, ox, oy

    def _ecran(self, pts, T):
        k, ox, oy = T
        pts = np.atleast_2d(pts)
        return QPolygonF([QPointF(ox + k * x, oy - k * y) for x, y in pts])

    def _pt(self, p, T):
        k, ox, oy = T
        return QPointF(ox + k * p[0], oy - k * p[1])

    # ---------------------------------------------------------------- peinture
    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), QColor(30, 32, 36))
        if self.dessin is None:
            return
        T = self._transfo()
        if self.dessin.cadre is not None:
            qp.setClipRect(self.rect().adjusted(6, 6, -6, -6))
        for f in self.dessin.formes:
            self._forme(qp, f, T)
        f_txt = QFont(self.font())
        for t in self.dessin.textes:
            f_txt.setPointSizeF(t.taille)
            f_txt.setItalic(True)
            qp.setFont(f_txt)
            qp.setPen(t.couleur)
            p = self._pt(t.p, T)
            larg = QFontMetricsF(f_txt).horizontalAdvance(t.texte)
            qp.drawText(QPointF(p.x() - larg / 2, p.y()), t.texte)
        self._boites = []
        visibles = [c for c in self.dessin.cotes if c.cle in self.cles_planche]
        for c in sorted(visibles, key=lambda c: c.cle == self.actif):
            self._cote(qp, c, T)
        qp.end()

    def _forme(self, qp, f, T):
        poly = self._ecran(f.pts, T)
        st = f.style
        if st in ("corps", "gland", "organe"):
            fond = {"corps": PEAU, "gland": PEAU_CLAIRE}.get(st, f.couleur or PEAU)
            qp.setBrush(QBrush(fond))
            qp.setPen(QPen(CONTOUR if st != "organe" else fond.lighter(130), 1.4))
            qp.drawPolygon(poly)
            return
        qp.setBrush(Qt.NoBrush)
        pen = {"contour": QPen(f.couleur or CONTOUR, 1.4),
               "construction": QPen(QColor(140, 140, 140), 1.0, Qt.DashLine),
               "axe": QPen(QColor(225, 165, 80), 1.0, Qt.DashDotLine),
               "plan": QPen(QColor(110, 145, 185), 1.0, Qt.DashLine),
               "fin": QPen(QColor(120, 120, 125), 0.8)}.get(st, QPen(CONTOUR, 1.2))
        qp.setPen(pen)
        if f.ferme:
            qp.drawPolygon(poly)
        else:
            qp.drawPolyline(poly)

    def _fleche(self, qp, a: QPointF, b: QPointF, couleur):
        """Pointe de flèche en b, venant de a."""
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = math.hypot(dx, dy)
        if n < 1e-6:
            return
        ux, uy = dx / n, dy / n
        L, l_ = 7.0, 3.0
        pts = QPolygonF([b, QPointF(b.x() - L * ux + l_ * uy, b.y() - L * uy - l_ * ux),
                         QPointF(b.x() - L * ux - l_ * uy, b.y() - L * uy + l_ * ux)])
        qp.setBrush(couleur)
        qp.drawPolygon(pts)
        qp.setBrush(Qt.NoBrush)

    def _cote(self, qp, c: Cote, T):
        actif = c.cle == self.actif
        couleur = ORANGE if actif else (BLEU if self.actif is None else QColor(110, 150, 195))
        qp.setPen(QPen(couleur, 2.4 if actif else 1.1))
        for p, q in c.ext:
            qp.setPen(QPen(couleur.darker(130), 0.8))
            qp.drawLine(self._pt(p, T), self._pt(q, T))
        qp.setPen(QPen(couleur, 2.4 if actif else 1.1))
        poly = self._ecran(c.pts, T)
        if c.genre == "repere":
            qp.drawLine(poly[0], poly[1])
            qp.setBrush(couleur)
            qp.drawEllipse(poly[0], 2.5, 2.5)
            qp.setBrush(Qt.NoBrush)
        else:
            qp.drawPolyline(poly)
            if len(poly) >= 2:
                self._fleche(qp, poly[1], poly[0], couleur)
                self._fleche(qp, poly[len(poly) - 2], poly[len(poly) - 1], couleur)
        # étiquette
        sym, ind = etiquette(c.cle)
        f1 = QFont(self.font())
        f1.setPointSizeF(10.5 if actif else 9.0)
        f1.setItalic(bool(P.definition(*c.cle).get("notation")))
        f1.setBold(actif)
        f2 = QFont(f1)
        f2.setPointSizeF(f1.pointSizeF() * 0.72)
        m1, m2 = QFontMetricsF(f1), QFontMetricsF(f2)
        larg = m1.horizontalAdvance(sym) + (m2.horizontalAdvance(ind) + 1 if ind else 0)
        haut = m1.height()
        a = self._pt(c.ancre, T)
        if c.genre == "repere":
            cx, cy = a.x(), a.y()
        else:
            sx, sy = c.decal
            nn = math.hypot(sx, sy) or 1.0
            dist = 4 + 0.5 * math.hypot(larg * sx / nn, haut * sy / nn) + 2
            cx, cy = a.x() + sx / nn * dist, a.y() - sy / nn * dist
        boite = QRectF(cx - larg / 2 - 3, cy - haut / 2 - 1, larg + 6, haut + 2)
        qp.setPen(QPen(couleur, 1.2 if actif else 0.8))
        qp.setBrush(QColor(30, 32, 36, 225))
        qp.drawRoundedRect(boite, 3, 3)
        qp.setBrush(Qt.NoBrush)
        qp.setPen(QColor(255, 230, 200) if actif else QColor(200, 225, 250))
        x = boite.left() + 3
        base = boite.top() + 1 + m1.ascent()
        qp.setFont(f1)
        qp.drawText(QPointF(x, base), sym)
        if ind:
            qp.setFont(f2)
            qp.drawText(QPointF(x + m1.horizontalAdvance(sym) + 1, base + m2.ascent() * 0.35), ind)
        self._boites.append((boite, c.cle))

    # ---------------------------------------------------------------- souris
    def _sous(self, pos):
        for boite, cle in reversed(self._boites):
            if boite.contains(pos):
                return cle
        return None

    def mouseMoveEvent(self, e):
        cle = self._sous(e.position())
        if cle != self._sous_souris:
            self._sous_souris = cle
            if cle is None:
                QToolTip.hideText()
                self.setCursor(Qt.ArrowCursor)
            else:
                m = P.definition(*cle)
                QToolTip.showText(e.globalPosition().toPoint(),
                                  f"<b>{m['libelle']}</b> ({m.get('cote', '')})<br>{m.get('aide', '')}", self)
                self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, e):
        cle = self._sous(e.position())
        if cle is not None:
            self.choisi.emit(*cle)


class PanneauSchemas(QWidget):
    """Choix de la planche, dessin coté, légende des réglages de la planche."""
    reglageChoisi = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.params = P.Parametres()
        self.planche = PLANCHES[0]
        self._survole = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        haut = QHBoxLayout()
        self.prec, self.suiv = QToolButton(), QToolButton()
        self.prec.setArrowType(Qt.LeftArrow)
        self.suiv.setArrowType(Qt.RightArrow)
        self.choix = QComboBox()
        for pl in PLANCHES:
            self.choix.addItem(tr(pl.titre))
        haut.addWidget(self.prec)
        haut.addWidget(self.choix, 1)
        haut.addWidget(self.suiv)
        lay.addLayout(haut)
        self.suivre = QCheckBox(tr("Suivre le réglage survolé"))
        self.suivre.setChecked(True)
        self.suivre.setToolTip(tr("Au survol d'un réglage dans le panneau des paramètres, affiche sa planche "
                                  "et met sa cote en évidence"))
        lay.addWidget(self.suivre)
        self.explication = QLabel()
        self.explication.setWordWrap(True)
        self.explication.setObjectName("aide")
        lay.addWidget(self.explication)

        separe = QSplitter(Qt.Vertical)
        self.toile = Toile()
        separe.addWidget(self.toile)
        self.legende = QTreeWidget()
        self.legende.setColumnCount(3)
        self.legende.setHeaderLabels([tr("Cote"), tr("Réglage"), tr("Valeur")])
        self.legende.setRootIsDecorated(False)
        self.legende.setMouseTracking(True)
        self.legende.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.legende.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.legende.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        separe.addWidget(self.legende)
        separe.setStretchFactor(0, 3)
        separe.setStretchFactor(1, 2)
        lay.addWidget(separe, 1)

        self.choix.currentIndexChanged.connect(self._sur_choix)
        self.prec.clicked.connect(lambda: self.choix.setCurrentIndex((self.choix.currentIndex() - 1) % len(PLANCHES)))
        self.suiv.clicked.connect(lambda: self.choix.setCurrentIndex((self.choix.currentIndex() + 1) % len(PLANCHES)))
        self.toile.choisi.connect(self._choisir)
        self.legende.itemEntered.connect(lambda it, _c: self.toile.surligner(it.data(0, Qt.UserRole)))
        self.legende.itemClicked.connect(lambda it, _c: self._choisir(*it.data(0, Qt.UserRole)))
        self._sur_choix(0)

    def _choisir(self, g, c):
        self.toile.surligner((g, c))
        self._selectionner_ligne((g, c))
        self.reglageChoisi.emit(g, c)

    def _sur_choix(self, i):
        self.planche = PLANCHES[i]
        self.explication.setText(tr(self.planche.explication))
        self._redessiner()

    def definir_params(self, params):
        self.params = params
        if self.isVisible():
            self._redessiner()

    def showEvent(self, e):
        super().showEvent(e)
        self._redessiner()

    def _redessiner(self):
        try:
            d = dessiner_planche(self.planche, self.params)
        except Exception:                      # réglages extrêmes : la planche ne doit jamais bloquer
            d = Dessin()
            d.texte((0, 0), "Planche indisponible pour ces réglages")
        self.toile.definir(d, self.planche.cles)
        self._remplir_legende()

    def _remplir_legende(self):
        self.legende.clear()
        for cle in self.planche.cles:
            m = P.definition(*cle)
            v = self.params.lire(*cle)
            dec = 0 if m.get("pas", 1) >= 1 else (1 if m["pas"] >= 0.1 else 2)
            sym, ind = etiquette(cle)
            it = QTreeWidgetItem([f"{sym}{('_' + ind) if ind else ''}", m["libelle"],
                                  f"{v:.{dec}f} {m.get('unite', '')}".strip()])
            it.setData(0, Qt.UserRole, cle)
            it.setToolTip(1, m.get("aide", ""))
            self.legende.addTopLevelItem(it)
        self._selectionner_ligne(self.toile.actif)

    def _selectionner_ligne(self, cle):
        for i in range(self.legende.topLevelItemCount()):
            it = self.legende.topLevelItem(i)
            it.setSelected(it.data(0, Qt.UserRole) == cle)

    def montrer(self, g, c):
        """Réglage survolé dans le panneau des paramètres."""
        if not g:
            self.toile.surligner(None)
            self._selectionner_ligne(None)
            return
        cle = (g, c)
        if self.suivre.isChecked() and cle not in self.planche.cles:
            pl = planche_de(cle)
            if pl is not None:
                self.choix.setCurrentIndex(PLANCHES.index(pl))
        if cle in self.planche.cles:
            self.toile.surligner(cle)
            self._selectionner_ligne(cle)
