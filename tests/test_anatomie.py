"""Anatomie interne : organes fermés, contenus dans la surface, robustes aux préréglages."""
import json
import random
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from modeleur import parametres as P
from modeleur.geometrie import construire_modele
from modeleur.geometrie.anatomie import ORGANES
from modeleur.geometrie.maillage import aire_volume, aretes_non_manifold

PREREGLAGES = sorted((Path(__file__).parents[1] / "prereglages").glob("*.json"))


def _verifier(m):
    an = m.anatomie()
    assert set(an) == set(ORGANES)
    for nom, piece in an.items():
        assert np.isfinite(piece.points).all(), nom
        assert aretes_non_manifold(piece.tous_triangles()) == 0, nom
        assert aire_volume(piece)[1] > 0, nom          # orientée vers l'extérieur
    return an


def test_organes_par_defaut():
    m = construire_modele(P.Parametres())
    an = _verifier(m)
    # le tissu caverneux est dans l'albuginée, elle-même plus petite que la gaine de Buck
    v = {n: aire_volume(p)[1] for n, p in an.items()}
    assert v["caverneux"] < v["albuginee"]
    assert v["uretre"] < v["spongieux"]
    # calcul paresseux et gardé
    assert m.anatomie() is an


def test_organes_dans_la_tige():
    """Dans la tige, chaque point des corps érectiles est à l'intérieur de la peau."""
    p = P.Parametres()
    m = construire_modele(p)
    prof, axe = m.contexte["profil"], m.axe
    for nom in ("albuginee", "spongieux", "veine_dorsale"):
        X = m.anatomie()[nom].points
        # abscisse et rayon de chaque point dans le repère de l'axe
        a = np.linspace(prof.a_p + 0.3, prof.a_d, 30)
        C, T, N, B = axe.evaluer(a)
        rho_ext, _ = prof.coeur(a[None, :], m.contexte["f"])
        phi = prof.P[:, 0]
        for k in range(len(a)):
            d = X - C[k]
            proche = np.abs(d @ T[k]) < 0.02
            if not proche.any():
                continue
            y, x = d[proche] @ N[k], d[proche] @ B[k]
            r = np.hypot(x, y)
            lim = np.interp(np.arctan2(x, y), phi, rho_ext[:, k], period=2 * np.pi)
            assert (r < lim - p.anatomie.epaisseur_peau * 0.5).all(), (nom, a[k])


@pytest.mark.parametrize("chemin", PREREGLAGES, ids=lambda c: c.stem)
def test_prereglages(chemin):
    d = json.loads(chemin.read_text(encoding="utf-8"))
    p, _ = P.Parametres.depuis_dict(d.get("parametres", d))
    _verifier(construire_modele(p))


def test_reglages_extremes():
    rng = random.Random(4)
    for _ in range(6):
        p = P.Parametres()
        for f in fields(P.Anatomie):
            meta = f.metadata
            setattr(p.anatomie, f.name, rng.choice([meta["mini"], meta["maxi"]]))
        p.socle.present = rng.random() < 0.5
        p.prepuce.present = rng.random() < 0.5
        _verifier(construire_modele(p))


def test_scene_anatomie_et_coupes():
    import pyvista as pv
    from modeleur.rendu.scene import Scene
    pl = pv.Plotter(off_screen=True, window_size=(300, 300))
    sc = Scene(pl)
    sc.afficher(construire_modele(P.Parametres()))
    sc.appliquer_affichage(anatomie=True)
    assert set(sc._anat) == set(ORGANES)
    sc.appliquer_affichage(coupe_sagittale=True, coupe_decalage=-0.6)
    assert any(k.startswith("bouchon_") for k in sc._anat)
    sc.appliquer_affichage(coupe_sagittale=False, coupe_transversale=True, coupe_position=40)
    assert "caverneux" in sc._anat and len(sc.plans_coupe()) == 1
    sc.afficher(construire_modele(P.Parametres()))          # mise à jour en place
    sc.appliquer_affichage(anatomie=False)
    assert not sc._anat
    pl.close()
