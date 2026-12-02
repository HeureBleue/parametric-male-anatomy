"""Érection partielle : identité à 100 %, tailles cohérentes, robustesse."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from modeleur import parametres as P
from modeleur.geometrie import construire_modele
from modeleur.geometrie.erection import appliquer_erection, etirement, pression

PREREGLAGES = sorted((Path(__file__).parents[1] / "prereglages").glob("*.json"))
REGLE = "Longueur à la règle (pubis → pointe)"
CIRC = "Circonférence plan intermédiaire"


def test_identite_a_100():
    p = P.Parametres()
    q, etat = appliquer_erection(p)
    assert q is p and etat.rigidite == 1.0
    a = construire_modele(p).pieces["verge"].points
    p.erection.taux = 99.999
    b = construire_modele(p).pieces["verge"].points
    assert a.shape == b.shape and np.abs(a - b).max() < 0.02      # continu en approchant 100 %


def test_loi_de_paroi():
    # souple puis bloquée : l'étirement atteint le verrou vers 35 mmHg puis ne bouge presque plus
    lam_v = 1.25
    l = [float(etirement(P_, 1.0, lam_v, 35.0, 1.0)) for P_ in (8.0, 20.0, 35.0, 100.0, 250.0)]
    assert l[0] == pytest.approx(1.0) and l[1] < l[2]
    assert l[2] == pytest.approx(lam_v, rel=1e-3)
    assert lam_v <= l[3] < lam_v * 1.01 and l[4] < lam_v * 1.03
    assert pression(0) == pytest.approx(8.0) and pression(100) == pytest.approx(100.0)
    assert pression(120) == pytest.approx(250.0)


def test_tailles_au_repos():
    p = P.Parametres()
    m100 = construire_modele(p)
    p.erection.taux = 0
    m0 = construire_modele(p)
    q, etat = appliquer_erection(p)
    # longueurs de la tige et circonférence : rapports demandés (peau mise à part)
    assert q.axe.longueur_proximale / p.axe.longueur_proximale == pytest.approx(0.70, abs=0.01)
    r = m0.mesures[CIRC] / m100.mesures[CIRC]
    assert 0.78 < r < 0.86
    assert etat.rigidite == 0.0 and etat.verrouillage == 0.0
    # au repos la tige pend : la pointe est bien plus bas que la base
    s, t = etat.profil
    assert np.degrees(t[-1]) < -45.0


def test_monotone():
    p = P.Parametres()
    circ, pointe = [], []
    for t in (0, 25, 50, 75, 100):
        p.erection.taux = t
        m = construire_modele(p)
        circ.append(m.mesures[CIRC])
        pointe.append(m.axe.evaluer(np.array([m.contexte["profil"].L]))[0][0][1])
    assert all(b >= a - 1e-6 for a, b in zip(circ, circ[1:]))
    assert pointe[0] < pointe[2] < pointe[4]


def test_peau_avance_sur_le_gland():
    p = P.Parametres()
    p.prepuce.present, p.prepuce.couverture, p.prepuce.recul = True, 0.0, 2.0
    p.erection.taux = 0
    q, _ = appliquer_erection(p)
    assert q.prepuce.recul < 2.0 or q.prepuce.couverture > 0.0


@pytest.mark.parametrize("chemin", PREREGLAGES, ids=lambda c: c.stem)
def test_prereglages_au_repos(chemin):
    d = json.loads(chemin.read_text(encoding="utf-8"))
    p, _ = P.Parametres.depuis_dict(d.get("parametres", d))
    for t in (0, 50):
        p.erection.taux = t
        m = construire_modele(p)
        assert np.isfinite(m.pieces["verge"].points).all()
        assert set(m.anatomie())


def test_reglages_extremes():
    rng = random.Random(7)
    for _ in range(8):
        p = P.Parametres()
        er = p.erection
        er.taux = rng.choice([0.0, 10.0, 45.0, 80.0, 120.0])
        er.rapport_longueur = rng.choice([0.35, 0.98])
        er.rapport_circonference = rng.choice([0.5, 0.98])
        er.tonus = rng.choice([-1.0, 1.0])
        p.posture.elevation = rng.choice([-30.0, 60.0])
        p.scrotum.present = rng.random() < 0.7
        m = construire_modele(p)
        assert np.isfinite(m.pieces["verge"].points).all()


@pytest.mark.parametrize("taux", [0.0, 40.0, 100.0])
def test_verge_et_scrotum_ne_se_traversent_pas(taux):
    """Hors de l'attache pubienne, aucun point de l'une n'est dans l'autre."""
    import pyvista as pv

    def poly(pc):
        f = [x for q in pc.quads for x in (4, *q)] + [x for t in pc.triangles for x in (3, *t)]
        return pv.PolyData(pc.points, np.array(f)).triangulate()

    p = P.Parametres()
    p.scrotum.peau_unique = False
    p.erection.taux = taux
    m = construire_modele(p)
    v, s = m.pieces["verge"], m.pieces["scrotum"]
    dedans = poly(v).select_enclosed_points(poly(s), tolerance=1e-6, check_surface=False)["SelectedPoints"]
    assert not (dedans.astype(bool) & (v.attributs["axial"] > 0.8)).any()
    dedans = poly(s).select_enclosed_points(poly(v), tolerance=1e-6, check_surface=False)["SelectedPoints"]
    assert not (dedans.astype(bool) & (s.points[:, 2] > 1.0)).any()


def test_peau_simulee():
    """Peau simulée : rien à 100 %, déterministe, plis bornés, jamais dans le corps."""
    from modeleur.geometrie import peau_simulee as PS
    from modeleur.geometrie.verge import construire_verge
    p = P.Parametres()
    q, etat = appliquer_erection(p)
    rv = construire_verge(q)
    assert PS.simuler_peau(rv.piece, rv.infos, etat, q) is None          # 100 % : inchangé
    p.erection.taux = 0
    q, etat = appliquer_erection(p)
    res = []
    for _ in range(2):
        rv = construire_verge(q)
        X0 = rv.piece.points.copy()
        r = PS.simuler_peau(rv.piece, rv.infos, etat, q)
        res.append(rv.piece.points.copy())
    assert np.array_equal(res[0], res[1])
    assert 0.0 < r["pli_max"] < 0.2 and r["deplacement_max"] < 1.0
    # la peau de la tige reste hors du corps sous-jacent
    pe = rv.infos["peau"]
    X = rv.piece.points[pe["idx"]]
    rr = np.linalg.norm(X - pe["centre"], axis=-1)
    tige = (pe["region"] == 2) & (pe["axial"] > pe["a_p"] + 1.5)
    assert (rr[tige] >= pe["corps"][tige] - 0.02).all()
    # aperçu : part de l'équilibre précédent, beaucoup moins d'itérations
    rv = construire_verge(q)
    assert PS.simuler_peau(rv.piece, rv.infos, etat, q, apercu=True)["iterations"] < r["iterations"]
    # sans plis ni souplesse particulière, les réglages restent bornés et finis
    p.erection.plis_peau, p.erection.souplesse_peau = 3.0, 3.0
    assert np.isfinite(construire_modele(p).pieces["verge"].points).all()


@pytest.mark.parametrize("taux", [0.0, 40.0, 100.0])
def test_peau_unique(taux):
    """Une seule nappe fermée : le sac prolonge la verge, sans bord ni arête non manifold,
    et sa poche ne traverse pas la verge."""
    import pyvista as pv
    from modeleur.geometrie.maillage import bilan_qualite
    p = P.Parametres()
    p.erection.taux = taux
    m = construire_modele(p)
    assert list(m.pieces) == ["verge"]
    v = m.pieces["verge"]
    assert np.isfinite(v.points).all()
    b = bilan_qualite(v)
    assert b["aretes_non_manifold"] == 0
    tri = v.tous_triangles()
    a = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, nb = np.unique(a, axis=0, return_counts=True)
    assert (nb == 2).all()                                   # surface fermée, sans couture
    w = v.attributs["poids_scrotum"]
    assert w.min() == 0.0 and w.max() == 1.0
    # transition continue : entre deux sommets voisins, le matériau change peu
    assert np.abs(w[a[:, 0]] - w[a[:, 1]]).max() < 0.25
    # la poche (loin de la couture) n'entre pas dans la verge d'origine
    ref = m.reperes["surface_parametrique"]
    poly = lambda pc: pv.PolyData(pc.points, pc.faces_vtk()).triangulate()  # noqa: E731
    debut = v.infos["peau_unique"]["debut_poche"]
    poche = v.points[debut:][w[debut:] > 0.99]
    dedans = pv.PolyData(poche).select_enclosed_points(poly(ref), tolerance=1e-6, check_surface=False)
    assert dedans["SelectedPoints"].mean() < 0.01


@pytest.mark.parametrize("attache", [0.3, 2.0, 4.0])
def test_peau_unique_orientation_coherente(attache):
    """Quelle que soit la longueur d'attache, chaque arête est parcourue une fois dans chaque
    sens (pas de poche retournée le long de la couture)."""
    p = P.Parametres()
    p.scrotum.attache_verge = attache
    for taux in (0.0, 100.0):
        p.erection.taux = taux
        t = construire_modele(p).pieces["verge"].tous_triangles()
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        _, nb = np.unique(e, axis=0, return_counts=True)
        assert (nb == 1).all(), (attache, taux)


def test_peau_unique_sac_plein():
    """La plénitude remplit le haut du sac : plus de volume sous la verge."""
    def volume(plenitude):
        from modeleur.geometrie.maillage import aire_volume
        p = P.Parametres()
        p.scrotum.plenitude = plenitude
        return aire_volume(construire_modele(p).pieces["verge"])[1]
    assert volume(1.0) > volume(0.0) + 2.0
