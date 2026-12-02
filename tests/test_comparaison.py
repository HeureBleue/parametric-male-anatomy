"""Objets et repères de taille : rapports, maillages et placement (sans interface)."""
import math

import numpy as np
import pytest

from modeleur import comparaison as CP
from modeleur.i18n import tr

MESURES = {
    "Longueur à la règle (pubis → pointe)": 13.4,
    "Circonférence plan intermédiaire": 12.2,
    "w_i · largeur": 4.0,
    "Volume de la tige et du gland": 137.9,
}


def test_valeurs_modele_ignore_les_absents_et_les_invalides():
    v = CP.valeurs_modele({**MESURES, "Volume de la tige et du gland": float("nan")})
    assert set(v) == {"longueur", "circonference", "largeur"}
    assert CP.valeurs_modele({}) == {}


def test_rapports_reperes_tries_du_plus_proche_au_plus_loin():
    r = CP.rapports_reperes(MESURES)
    assert set(r) == set(CP.GRANDEURS)
    for g, lignes in r.items():
        assert len(lignes) == sum(1 for x in CP.REPERES if x.grandeur == g)
        ecarts = [abs(math.log(k)) for _, k in lignes]
        assert ecarts == sorted(ecarts)
    main = next(k for rep, k in r["longueur"] if rep.nom.startswith("Main adulte"))
    assert main == pytest.approx(13.4 / 18.5)


def test_rapports_objet():
    lignes = {g: (m, o, k) for g, m, o, k in CP.rapports_objet(MESURES, "canette")}
    assert set(lignes) == {"longueur", "largeur", "circonference", "volume"}
    assert lignes["longueur"] == (13.4, 11.5, pytest.approx(13.4 / 11.5))
    assert lignes["volume"][2] == pytest.approx(137.9 / 330)
    # la feuille A4 n'a ni tour ni volume
    assert {g for g, *_ in CP.rapports_objet(MESURES, "a4")} == {"longueur", "largeur"}
    assert CP.rapports_objet(MESURES, "inconnu") == []


def test_textes_traduits():
    from modeleur import i18n
    avant = i18n.langue()
    i18n.definir_langue("en")
    try:
        i18n.MANQUANTS.clear()
        for o in CP.OBJETS.values():
            tr(o.nom)
        for r in CP.REPERES:
            tr(r.nom)
        for titre, _, _ in CP.GRANDEURS.values():
            tr(titre)
        assert not i18n.MANQUANTS, sorted(i18n.MANQUANTS)
    finally:
        i18n.definir_langue(avant)


@pytest.mark.parametrize("cle", list(CP.OBJETS))
def test_maillage_objet(cle):
    from modeleur.rendu import objets
    o = CP.OBJETS[cle]
    parties = objets.maillages(cle)
    assert parties
    tous = np.vstack([m.points for m, _, _ in parties])
    assert np.isfinite(tous).all()
    # dimensions du maillage proches de celles annoncées (grand axe z, largeur y)
    etendue = tous.max(0) - tous.min(0)
    assert etendue[2] == pytest.approx(o.longueur, rel=0.12)
    assert etendue[1] == pytest.approx(o.largeur, rel=0.25)
    for m, couleur, opacite in parties:
        assert m.n_points > 0 and couleur.startswith("#") and 0 < opacite <= 1


@pytest.mark.parametrize("pose", ["le_long", "debout"])
def test_placement_a_cote_du_modele(pose):
    from modeleur.rendu import objets
    bornes = (-2.0, 2.0, -6.0, 3.0, -1.0, 14.0)
    for cle in CP.OBJETS:
        M = objets.placement(cle, bornes, pose)
        P = np.vstack([m.points for m, _, _ in objets.maillages(cle)])
        Q = P @ M[:3, :3].T + M[:3, 3]
        assert Q[:, 0].min() > bornes[1], cle          # entièrement du côté +x, sans toucher le modèle
        if pose == "debout":
            assert Q[:, 1].min() == pytest.approx(bornes[2], abs=0.3), cle   # posé au sol
            assert np.ptp(Q[:, 1]) == pytest.approx(CP.OBJETS[cle].longueur, rel=0.12)


@pytest.mark.parametrize("angle", [0.0, 35.0, -60.0])
def test_placement_parallele_a_la_verge(angle):
    """Couché : le grand axe de l'objet suit la direction de la règle dorsale (axe principal),
    l'objet commence au plan pubien et ne touche aucun point du modèle."""
    from modeleur.rendu import objets
    a = np.radians(angle)
    d = np.array([0.0, np.sin(a), np.cos(a)])
    n = np.array([0.0, np.cos(a), -np.sin(a)])
    J = np.array([0.0, 1.0, 0.0])
    rng = np.random.default_rng(0)
    # nuage « verge » : cylindre de rayon 2 le long de d, sur 14 cm
    s, t = rng.uniform(0, 14, 4000), rng.uniform(0, 2 * np.pi, 4000)
    pts = J + np.outer(s, d) + 2 * np.outer(np.cos(t), [1, 0, 0]) + 2 * np.outer(np.sin(t), n) - 2 * n
    regle = {"origine": J, "direction": d, "normale": n, "longueur": 14.0}
    for cle in CP.OBJETS:
        M = objets.placement_le_long(cle, regle, pts)
        assert np.allclose(M[:3, 2], d)                           # grand axe ∥ verge
        assert np.isclose(np.linalg.det(M[:3, :3]), 1.0)
        P = np.vstack([m.points for m, _, _ in objets.maillages(cle)])
        Q = P @ M[:3, :3].T + M[:3, 3]
        assert Q[:, 0].min() > pts[:, 0].max(), cle               # à côté, sans chevauchement
        assert ((Q - J) @ d).min() > -0.6, cle                    # part du plan pubien
