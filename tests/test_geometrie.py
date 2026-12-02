"""Tests du moteur géométrique : exactitude mathématique, qualité de surface, robustesse."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from modeleur import parametres as P
from modeleur.geometrie import construire_modele
from modeleur.geometrie import fonctions as F
from modeleur.geometrie.axe import construire_axe
from modeleur.geometrie.maillage import bilan_qualite

RACINE = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- briques
def test_transition_cinfini():
    x = np.linspace(-0.5, 1.5, 4001)
    y = F.transition(x)
    assert y[0] == 0 and y[-1] == 1 and np.all(np.diff(y) >= 0)
    # dérivées numériques quasi nulles aux bords de la transition
    h = x[1] - x[0]
    d1 = np.gradient(y, h)
    assert abs(d1[np.searchsorted(x, 0.02)]) < 1e-15 and abs(d1[np.searchsorted(x, 0.98)]) < 1e-15
    assert d1.max() == pytest.approx(2.0, rel=1e-2)


def test_bosse_angulaire():
    phi = np.linspace(-np.pi, np.pi, 3601)
    b = F.bosse_angulaire(phi, np.radians(30))
    assert b.max() == pytest.approx(1.0) and b.min() == pytest.approx(0.0, abs=1e-12)
    assert F.bosse_angulaire(np.radians(30), np.radians(30)) == pytest.approx(0.5, abs=0.02)


def test_perimetre_cercle():
    phi = 2 * np.pi * np.arange(2048) / 2048
    assert F.perimetre_polaire(np.full(2048, 2.0), phi) == pytest.approx(4 * np.pi, rel=1e-5)


# --------------------------------------------------------------------------- axe
def _double_reflexion(points, tangentes, r0):
    """Repère à rotation minimale de référence (Wang, Jüttler, Zheng, Liu 2008)."""
    r = [r0]
    for i in range(len(points) - 1):
        v1 = points[i + 1] - points[i]
        c1 = v1 @ v1
        rL = r[i] - (2 / c1) * (v1 @ r[i]) * v1
        tL = tangentes[i] - (2 / c1) * (v1 @ tangentes[i]) * v1
        v2 = tangentes[i + 1] - tL
        c2 = v2 @ v2
        r.append(rL if c2 < 1e-30 else rL - (2 / c2) * (v2 @ rL) * v2)
    return np.array(r)


def test_repere_bishop_analytique_contre_double_reflexion():
    po = P.Posture(elevation=35, courbure_laterale=-30, position_courbure_laterale=0.4, azimut=15)
    axe, _ = construire_axe(po, 15.0, 15.5, 1.8, n=4096, flexion=(0.9, 5.0, 5.0, 25.0, 15.0))
    C, T, N, B = axe.evaluer(axe.s)
    ref = _double_reflexion(axe.points, T, N[0])
    ecart = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ref, N), -1, 1)))
    assert ecart.max() < 0.05
    # orthonormalité
    assert np.allclose(np.einsum("ij,ij->i", T, N), 0, atol=1e-12)
    assert np.allclose(np.linalg.norm(B, axis=1), 1, atol=1e-12)


@pytest.mark.parametrize("theta_p,theta_d", [(0, 0), (25, 0), (0, -30), (20, 20), (35, -25), (-60, -20)])
def test_angles_de_flexion_entre_plans(theta_p, theta_d):
    """Schéma A : l'angle entre deux plans successifs (normales = tangentes) vaut θ_p puis θ_d,
    la courbure est nulle aux plans proximal et pré-coronal, sans dépassement entre les plans."""
    a_p, L_p, L_i = 0.9, 4.5, 4.2
    po = P.Posture(elevation=0)
    axe, _ = construire_axe(po, 14.0, 14.5, 1.8, flexion=(a_p, L_p, L_i, theta_p, theta_d))
    _, T, _, _ = axe.evaluer(np.array([a_p, a_p + L_p, a_p + L_p + L_i]))
    tangage = np.degrees(np.arcsin(T[:, 1]))
    assert tangage[1] - tangage[0] == pytest.approx(theta_p, abs=0.02)
    assert tangage[2] - tangage[1] == pytest.approx(theta_d, abs=0.02)
    k = axe.courbure(np.array([a_p, a_p + L_p + L_i]))
    assert np.all(k < 2e-3)
    # pas de dépassement : sur chaque segment, l'angle reste entre ses valeurs aux plans
    for a, b, v0, v1 in ((a_p, a_p + L_p, 0, theta_p), (a_p + L_p, a_p + L_p + L_i, theta_p, theta_p + theta_d)):
        sel = (axe.s >= a) & (axe.s <= b)
        t = np.degrees(axe.tangage[sel])
        assert t.min() >= min(v0, v1) - 0.02 and t.max() <= max(v0, v1) + 0.02


def test_longueur_axe():
    po = P.Posture(elevation=30, courbure_laterale=20)
    axe, _ = construire_axe(po, 13.0, 13.0, 1.8, flexion=(0.9, 4.0, 4.0, -40.0, 15.0))
    C, *_ = axe.evaluer(np.linspace(0, 13, 20001))
    assert np.linalg.norm(np.diff(C, axis=0), axis=1).sum() == pytest.approx(13.0, rel=1e-5)


# --------------------------------------------------------------------------- surface
def test_modele_par_defaut_ferme_et_oriente():
    # les rides du dartos sont un relief voulu : la douceur se juge sans elles
    # qualité jugée sur un calcul à froid : un départ à chaud (petit réglage) donne un équilibre
    # voisin, à peine moins lisse (≈ +1° sur le 99e centile), qui dépendrait de l'ordre des tests
    from modeleur.geometrie import peau_unique, scrotum
    peau_unique._CACHE.clear()
    scrotum._CACHE.clear()
    p = P.Parametres()
    p.scrotum.rides = 0.0
    m = construire_modele(p)
    for nom, piece in m.pieces.items():
        b = bilan_qualite(piece)
        assert b["fini"], nom
        assert b["aretes_non_manifold"] == 0, nom
        assert b["volume"] > 0, nom          # normales sortantes
        assert b["aire_min"] > 0, nom        # aucun triangle dégénéré
        assert b["diedre_p99"] < 25, nom     # surface lisse presque partout


def _sans_details(p):
    p.details.raphe = 0
    p.details.veines = False
    p.coupe.sillon_dorsal = 0
    p.coupe.sillons_ventraux = 0
    p.gland.meat_profondeur = 0
    p.prepuce.present = False
    return p


def _coupe_maillage(m, a):
    """Distances, mesurées sur le maillage, de l'axe aux surfaces dorsale, ventrale et latérales
    dans le plan perpendiculaire à l'axe en a (intersection des méridiens avec le plan)."""
    piece = m.pieces["verge"]
    nt, nphi = piece.grille
    from modeleur.geometrie.maillage import topologie_grille
    idx, *_ = topologie_grille(nt, nphi)
    C, T, N, B = (v[0] for v in m.axe.evaluer(np.array([a])))
    out = []
    for j in (0, nphi // 2, nphi // 4, 3 * nphi // 4):
        X = piece.points[idx[:, j]]
        d = (X - C) @ T
        k = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0][0]
        t = -d[k] / (d[k + 1] - d[k])
        out.append(float(np.linalg.norm(X[k] + t * (X[k + 1] - X[k]) - C)))
    return out


@pytest.mark.parametrize("graine", range(4))
def test_cotes_du_schema_respectees(graine):
    """Schéma A, B, C : h_d, h_v et w mesurés sur le maillage dans les trois plans de référence."""
    rng = random.Random(graine)
    p = _sans_details(P.Parametres())
    if graine:
        for g in ("epaisseurs", "largeurs"):
            for meta in P.definitions(g):
                p.ecrire(g, meta["nom"], rng.uniform(1.2, 2.6) * (1.6 if g == "largeurs" else 1.0))
        p.coupe.decalage_spongieux = 0.5 * min(p.epaisseurs.ventrale_proximale, p.epaisseurs.ventrale_intermediaire,
                                               p.epaisseurs.ventrale_distale)
        p.coupe.rayon_spongieux = 0.4 * p.coupe.decalage_spongieux
        p.axe.flexion_proximale, p.axe.flexion_distale = rng.uniform(-30, 30), rng.uniform(-30, 30)
    m = construire_modele(p)
    a_p = p.socle.rayon_raccord
    ep, la, ax = p.epaisseurs, p.largeurs, p.axe
    plans = ((a_p, ep.dorsale_proximale, ep.ventrale_proximale, la.proximale),
             (a_p + ax.longueur_proximale, ep.dorsale_intermediaire, ep.ventrale_intermediaire, la.intermediaire),
             (a_p + ax.longueur_proximale + ax.longueur_intermediaire, ep.dorsale_distale, ep.ventrale_distale,
              la.distale))
    for a, h_d, h_v, w in plans:
        d, v, g1, g2 = _coupe_maillage(m, a)
        assert d == pytest.approx(h_d, rel=3e-3)
        assert v == pytest.approx(h_v, rel=3e-3)
        assert g1 + g2 == pytest.approx(w, rel=3e-3)
    L = a_p + ax.longueur_proximale + ax.longueur_intermediaire + ax.longueur_precoronale + p.gland.longueur
    assert m.mesures["Longueur totale (axe)"] == pytest.approx(L)


def test_largeur_intermediaire_maximale_au_plan():
    """Plus large au plan intermédiaire qu'aux deux autres : le maximum de w est sur ce plan
    et vaut la largeur réglée (pas de dépassement plus loin le long de l'axe), même avec des
    longueurs très inégales."""
    p = _sans_details(P.Parametres())
    p.axe.longueur_proximale, p.axe.longueur_intermediaire = 2.0, 7.0
    p.largeurs.intermediaire = p.largeurs.proximale + 1.5
    m = construire_modele(p)
    a_i = p.socle.rayon_raccord + p.axe.longueur_proximale
    a = np.linspace(a_i - 1.5, a_i + 6.0, 31)
    w = np.array([sum(_coupe_maillage(m, x)[2:]) for x in a])
    assert w.max() == pytest.approx(p.largeurs.intermediaire, rel=5e-3)
    assert abs(a[np.argmax(w)] - a_i) < 0.5


def test_relation_spongieux_tangent():
    """Schéma C : si δ_s + R_s dépasse h_v, le corps spongieux fait saillie et h_v = δ_s + R_s."""
    p = _sans_details(P.Parametres())
    p.coupe.decalage_spongieux, p.coupe.rayon_spongieux = 1.9, 0.6
    m = construire_modele(p)
    assert m.mesures["h_v,p · épaisseur ventrale"] == pytest.approx(2.5, rel=1e-3)
    assert any("δ_s + R_s > h_v" in r for r in m.remarques)


def test_gland_tangent_aux_cercles_de_construction():
    """Schéma A : le profil dorsal du gland touche le cercle coronal (rayon R_c) à son sommet,
    puis la sphère apicale (rayon R_a) jusqu'à la pointe, sur l'axe."""
    from modeleur.geometrie.verge import Profil
    p = _sans_details(P.Parametres())
    phi = 2 * np.pi * np.arange(64) / 64
    prof = Profil(p, phi, p.socle.rayon_raccord)
    a = np.linspace(prof.a_c0 - 0.2, prof.L, 6000)[None, :]
    rho, _ = prof.coeur(a, p.socle.rayon_raccord)
    r0 = rho[0]
    assert r0.max() == pytest.approx(prof.rho_top[0, 0], abs=2e-3)            # sommet de la couronne
    assert a[0, np.argmax(r0)] == pytest.approx(prof.s_c[0, 0], abs=0.01)
    pointe = a[0] > prof.t2[0][0, 0] + 0.01                                    # arc de la sphère apicale
    assert np.allclose(np.hypot(a[0, pointe] - prof.x2, r0[pointe]), p.gland.rayon_apical, atol=1e-3)
    assert r0[-1] == pytest.approx(0.0, abs=1e-6)


def test_arrondi_section_en_vue_de_face():
    from modeleur.geometrie.verge import Profil
    p = P.Parametres()
    phi = np.arange(64) * (2 * np.pi / 64)
    sections = []
    couronnes = []
    for arrondi in (0, 50, 100):
        p.coupe.arrondi_section = arrondi
        prof = Profil(p, phi, p.socle.rayon_raccord)
        sections.append(prof.enveloppe(prof.a_d).ravel())
        couronnes.append(prof.rho_top.copy())
    assert np.allclose(sections[1], (sections[0] + sections[2]) / 2)
    assert np.allclose(sections[0][::16], sections[2][::16])
    x = sections[2] * np.sin(phi)
    y = sections[2] * np.cos(phi)
    hauteur = np.where(y >= 0, sections[2][0], sections[2][32])
    assert np.allclose((x / sections[2][16])**2 + (y / hauteur)**2, 1)
    assert not np.allclose(couronnes[0], couronnes[2])


@pytest.mark.parametrize("recul", [0.0, 3.0, 6.0])
def test_attache_ventrale_du_prepuce_retracte(recul):
    from modeleur.geometrie.verge import PREPUCE, Profil
    p = P.Parametres()
    p.prepuce.couverture = 0.0
    p.prepuce.recul = recul
    attr = construire_modele(p).pieces["verge"].attributs
    prof = Profil(p, np.array([0.0, np.pi]), p.socle.rayon_raccord)

    def extremite(angle):
        peau = (attr["region"] == PREPUCE) & np.isclose(attr["angle"], angle)
        return attr["axial"][peau].max()

    insertion = prof.s_c_ventral + 0.35 * (prof.L - prof.s_c_ventral)
    # les pans convergent en V vers le frein (au moins 5 mm), sans dépasser l'insertion ni
    # former une longue languette (V borné à 1,2 cm au-delà de l'obliquité de la couronne)
    v = extremite(np.pi) - extremite(np.pi / 2)
    assert extremite(np.pi) <= insertion + 0.15
    assert 0.5 < v < 1.2 + 0.8          # + obliquité de la couronne entre flanc et ventre
    assert extremite(np.pi / 2) < prof.s_c_ventral - recul
    assert extremite(np.pi / 2) == pytest.approx(extremite(3 * np.pi / 2), abs=0.1)


def test_creux_dorsal_et_abaissement_apical():
    from modeleur.geometrie.verge import Profil
    p = _sans_details(P.Parametres())
    p.scrotum.present = False          # on compare la verge seule, sommet par sommet
    p.gland.meat_profondeur = 0.0
    phi = np.array([0.0, np.pi])
    prof = Profil(p, phi, p.socle.rayon_raccord)
    milieu = (prof.t1[0] + prof.t2[0]) / 2
    initial = prof.profil_gland(milieu)
    p.gland.creux_dorsal = 0.25
    assert (initial - prof.profil_gland(milieu)).ravel() == pytest.approx([0.25, 0.0])
    modele = construire_modele(p)
    p.gland.abaissement_apical = 0.5
    abaisse = construire_modele(p)
    points = modele.pieces["verge"].points
    difference = abaisse.pieces["verge"].points - points
    normale = modele.axe.evaluer(np.array([prof.L]))[2][0]
    assert difference[-1] == pytest.approx(-0.5 * normale)
    avant = modele.pieces["verge"].attributs["axial"] <= prof.s_c.min()
    assert np.allclose(difference[avant], 0.0)


def test_migration_format_1():
    """Un fichier de l'ancienne paramétrisation (circonférences) est converti sans perte grossière."""
    from modeleur.fichiers.parametres_json import depuis_json
    ancien = {"format": "modeleur3d-parametres", "version": 1, "parametres": {
        "tige": {"longueur": 15.0, "circonference_base": 12.5, "circonference_milieu": 12.0,
                 "circonference_distale": 11.5, "rapport_largeur_hauteur": 1.1},
        "posture": {"elevation": 10, "courbure_dorsale": 30, "position_courbure": 0.5}}}
    p, _, rq = depuis_json(ancien)
    assert any("format 1" in r for r in rq) and not any("{g}" in r or "ignor" in r for r in rq)
    assert p.axe.flexion_proximale == pytest.approx(15) and p.axe.flexion_distale == pytest.approx(15)
    m = construire_modele(p)
    assert m.mesures["Longueur totale (axe)"] == pytest.approx(15.0)
    assert m.mesures["Circonférence plan intermédiaire"] == pytest.approx(12.0, rel=0.05)


def test_lissage_converge_avec_la_resolution():
    """Sur une surface lisse, l'angle entre facettes voisines décroît quand on raffine."""
    angles = []
    for na, nt in ((64, 130), (128, 260), (256, 520)):
        p = P.Parametres()
        p.details.veines = False
        p.gland.meat_profondeur = 0
        p.prepuce.present = False
        p.scrotum.present = False      # lissage de la verge seule
        p.maillage.resolution_angulaire, p.maillage.resolution_axiale = na, nt
        angles.append(bilan_qualite(construire_modele(p).pieces["verge"])["diedre_p99"])
    assert angles[0] > angles[1] > angles[2]
    assert angles[2] < 0.6 * angles[0]


def test_meme_topologie_pour_tous_reglages_geometriques():
    """La topologie ne dépend que de la résolution : mise à jour en place possible.
    (Avec la peau unique, la couture suit le sac : sa topologie peut changer.)"""
    a = P.Parametres()
    a.scrotum.peau_unique = False
    a = construire_modele(a)
    p = P.Parametres()
    p.scrotum.peau_unique = False
    p.prepuce.couverture = 1.0
    p.socle.present = False
    p.axe.longueur_proximale = 2
    b = construire_modele(p)
    assert a.signature_topologie() == b.signature_topologie()


def _aleatoire(rng):
    p = P.Parametres()
    for g in P.GROUPES:
        if g == "maillage":
            continue
        for m in P.definitions(g):
            if m["type"] == "bool":
                v = rng.random() < 0.7
            elif m["type"] == "int":
                v = rng.randint(m["mini"], min(m["maxi"], m["mini"] + 50))
            else:
                v = rng.uniform(m["mini"], m["maxi"])
            p.ecrire(g, m["nom"], v)
    p.maillage.resolution_angulaire = rng.choice([32, 64, 96])
    p.maillage.resolution_axiale = rng.choice([60, 120, 200])
    p.maillage.resolution_scrotum = rng.choice([8, 16, 24])
    return p


@pytest.mark.parametrize("graine", range(60))
def test_robustesse_reglages_aleatoires(graine):
    """N'importe quelle combinaison de réglages dans les bornes donne un maillage fermé et fini."""
    rng = random.Random(graine)
    p = _aleatoire(rng)
    m = construire_modele(p)
    for nom, piece in m.pieces.items():
        assert np.isfinite(piece.points).all(), (graine, nom)
        assert np.isfinite(piece.normales).all(), (graine, nom)
        b = bilan_qualite(piece)
        assert b["aretes_non_manifold"] == 0, (graine, nom)
        assert b["volume"] > 0, (graine, nom)


@pytest.mark.parametrize("valeur", ["min", "max"])
def test_reglages_extremes(valeur):
    """Tous les réglages simultanément à leur borne."""
    p = P.Parametres()
    for g in P.GROUPES:
        if g == "maillage":
            continue
        for m in P.definitions(g):
            if m["type"] != "bool":
                p.ecrire(g, m["nom"], m["mini"] if valeur == "min" else m["maxi"])
    m = construire_modele(p)
    for piece in m.pieces.values():
        assert np.isfinite(piece.points).all()
        assert bilan_qualite(piece)["aretes_non_manifold"] == 0


def test_prereglages_lisibles():
    from modeleur.fichiers.parametres_json import charger
    fichiers = sorted((RACINE / "prereglages").glob("*.json"))
    assert fichiers
    for f in fichiers:
        p, _, remarques = charger(f)
        assert not remarques, (f.name, remarques)
        construire_modele(p)


def test_json_bornage_et_cles_inconnues(tmp_path):
    from modeleur.fichiers.parametres_json import charger
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"parametres": {"axe": {"longueur_proximale": 999, "inconnu": 1}, "bidon": {}}}),
                 encoding="utf-8")
    p, _, rq = charger(f)
    assert p.axe.longueur_proximale == 14.0
    assert len(rq) == 3
