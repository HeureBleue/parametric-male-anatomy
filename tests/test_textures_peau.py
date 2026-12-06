"""Textures de peau (rendu/peau.py, donnees/textures_peau.json)."""
import numpy as np
import pytest

from modeleur import parametres as P
from modeleur.geometrie.modele import construire_modele
from modeleur.rendu import peau

pytestmark = pytest.mark.skipif(not peau.textures_disponibles(), reason="bibliothèque de textures absente")


def test_palettes_lues():
    pal = peau.palettes()
    assert len(pal) >= 4
    for zones in pal.values():
        assert {"peau_exterieure", "peau_scrotale", "gland"} <= set(zones)
        assert all(v.startswith("#") and len(v) == 7 for v in zones.values())


def test_coordonnees_materielles_du_prepuce():
    """Le prépuce simulé reçoit des coordonnées matérielles : elles ne bougent pas quand la
    peau glisse (rétraction), contrairement à la position des sommets."""
    p = P.Parametres()
    p.prepuce.physique = True
    p.erection.taux = 100.0
    a = construire_modele(p).pieces["verge"]
    m, sac = peau.materielles("verge", a)
    assert m.shape == sac.shape == (len(a.points), 3)
    assert np.isfinite(m).all()
    ok = np.isfinite(a.attributs["materiel_s"])
    assert ok.sum() > 100
    p.prepuce.manipulation = -100.0
    b = construire_modele(p).pieces["verge"]
    ok_b = np.isfinite(b.attributs["materiel_s"])
    assert ok_b.sum() == ok.sum()
    assert np.allclose(np.sort(a.attributs["materiel_s"][ok]), np.sort(b.attributs["materiel_s"][ok_b]))


def test_shader_avec_textures_compile(tmp_path):
    """Textures et palette : le GLSL compile, l'image change, la palette fixe les couleurs."""
    import pyvista as pv
    import vtk
    from modeleur.rendu.scene import Scene
    journal = tmp_path / "vtk.log"
    ow = vtk.vtkFileOutputWindow()
    ow.SetFileName(str(journal))
    ancien = vtk.vtkOutputWindow.GetInstance()
    vtk.vtkOutputWindow.SetInstance(ow)
    try:
        m = construire_modele(P.Parametres())
        images = []
        palette = sorted(peau.palettes())[-1]
        for changes in ({}, {"textures": True}, {"textures": True, "carnation": palette}):
            pl = pv.Plotter(off_screen=True, window_size=(200, 200))
            sc = Scene(pl)
            sc.afficher(m)
            if changes:
                sc.appliquer_materiau(**changes)
            images.append(pl.screenshot(None, return_img=True).astype(float))
            if "carnation" in changes:
                assert sc.materiau.peau == peau.palettes()[palette]["peau_exterieure"].lower()
            pl.close()
    finally:
        vtk.vtkOutputWindow.SetInstance(ancien)
    texte = journal.read_text(errors="replace") if journal.exists() else ""
    assert "error" not in texte.lower(), texte[:2000]
    assert np.abs(images[1] - images[0]).mean() > 0.2       # grain visible
    assert images[2].mean() < images[1].mean() - 5          # dernière palette : la plus foncée
