"""Tests du scrotum simulé, du réseau de veines, de la longueur mesurée et du rendu de peau."""
import numpy as np
import pytest

from modeleur import parametres as P
from modeleur.geometrie import construire_modele
from modeleur.geometrie import scrotum as S
from modeleur.geometrie import veines as V
from modeleur.geometrie.maillage import bilan_qualite


def _polydata(piece):
    import pyvista as pv
    tri = piece.tous_triangles()
    return pv.PolyData(piece.points, np.column_stack([np.full(len(tri), 3), tri]).ravel())


def _ellipsoide(centre, demi, R, n=24):
    u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n))
    E = np.column_stack([(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()])
    return centre + (E * demi) @ R.T


# --------------------------------------------------------------------------- scrotum
def _separes():
    """Verge et scrotum en deux pièces (sans la peau unique), pour tester le sac seul."""
    p = P.Parametres()
    p.scrotum.peau_unique = False
    return p


def test_testicules_dans_le_sac():
    """Après simulation, les deux testicules sont entièrement à l'intérieur de la peau."""
    import pyvista as pv
    S._CACHE.clear()
    m = construire_modele(_separes())
    sc = m.pieces["scrotum"]
    infos = sc.infos
    assert infos["iterations"] > 0
    sac = _polydata(sc)
    for c in infos["testicules"]:
        pts = _ellipsoide(np.asarray(c), np.asarray(infos["demi_axes"]), np.asarray(infos["rotation"]))
        dist = pv.PolyData(pts).compute_implicit_distance(sac)["implicit_distance"]
        assert dist.max() < 0.15, dist.max()        # pénétration négligeable (contact pénalisé)
    # un testicule de chaque côté du raphé (septum)
    xs = sorted(float(c[0]) for c in infos["testicules"])
    assert xs[0] < 0 < xs[1]


def test_scrotum_deterministe_et_cache():
    S._CACHE.clear()
    a = construire_modele(_separes()).pieces["scrotum"].points
    S._CACHE.clear()
    b = construire_modele(_separes()).pieces["scrotum"].points
    assert np.array_equal(a, b)
    # changer un réglage de la verge sans effet sur le sac (couleur, prépuce…) réutilise le calcul
    # (seul le contact final avec la surface de la verge peut encore creuser un peu la peau)
    complets = lambda: [k for k in S._CACHE._d if k[0] == "complet"]  # noqa: E731
    assert len(complets()) == 1
    p = _separes()
    p.prepuce.present = False
    c = construire_modele(p).pieces["scrotum"].points
    assert len(complets()) == 1                  # pas de nouvelle simulation
    assert np.abs(a - c).max() < 0.3


def test_pesanteur_et_contraction():
    """Relâché, le sac pend plus bas que contracté (froid)."""
    def bas(relachement, contraction):
        p = _separes()
        p.scrotum.relachement, p.scrotum.contraction = relachement, contraction
        return construire_modele(p).pieces["scrotum"].points[:, 1].min()
    assert bas(1.0, 0.0) < bas(0.0, 1.0) - 0.5


def test_options_scrotum():
    p = _separes()
    p.scrotum.physique = False
    sc = construire_modele(p).pieces["scrotum"]
    b = bilan_qualite(sc)
    assert b["aretes_non_manifold"] == 0 and b["volume"] > 0
    p.scrotum.present = False
    assert "scrotum" not in construire_modele(p).pieces


# --------------------------------------------------------------------------- veines
RAYON = (0.0, 0.1, np.full(200, 1.6))


def _reseau(graine=7, **kw):
    d = P.Details()
    d.veines_graine = graine
    for k, v in kw.items():
        setattr(d, k, v)
    journal = []
    return V._generer(d, RAYON, 0.0, 12.0, journal=journal), journal


def test_reseau_deterministe_par_graine():
    a, _ = _reseau(7)
    b, _ = _reseau(7)
    c, _ = _reseau(8)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    assert len(a) != len(c) or any(not np.array_equal(x, y) for x, y in zip(a, c))


@pytest.mark.parametrize("graine", range(8))
def test_reseau_arborescent(graine):
    """Arbre enraciné à la base : les troncs partent de la base, chaque autre vaisseau naît sur
    un vaisseau existant, le calibre ne fait que décroître, et les divisions suivent Murray."""
    reseau, journal = _reseau(graine, veines_ramification=0.8)
    assert reseau
    debut_min = min(v[0, 0] for v in reseau)
    assert debut_min < 0.0                                  # la veine dorsale sort du pubis
    for v in reseau:
        assert np.all(np.diff(v[:, 2]) <= 1e-12), "le calibre doit décroître le long d'un vaisseau"
    tous = np.vstack(reseau)
    for v in reseau:
        if v[0, 0] < 0.08 * 12.0:                           # troncs partant de la base
            continue
        autres = tous[tous[:, 3] != v[0, 3]]
        da = autres[:, 0] - v[0, 0]
        ds = np.angle(np.exp(1j * (autres[:, 1] - v[0, 1]))) * 1.6
        assert np.hypot(da, ds).min() < 3 * V.PAS, "vaisseau sans parent"
    affluents = [j for j in journal if j[0] == "affluent"]
    assert affluents
    for _, gen, r_av, r_ap, r_f, _a in affluents:
        assert r_av ** 3 == pytest.approx(r_ap ** 3 + r_f ** 3, rel=1e-9)
        assert r_f < r_av and gen >= 1
    assert sum(1 for j in journal if j[0] == "dorsale") == 1     # une bifurcation dorsale


@pytest.mark.parametrize("graine", range(8))
def test_veine_dorsale_mediane(graine):
    """Cas habituel : la veine dorsale superficielle suit la ligne médiane du dos sur la tige
    et ne se divise qu'à l'approche du gland ; à la racine elle est inclinée d'un côté.
    Variante dédoublée : division en deux veines dorsolatérales dans la première moitié."""
    reseau, journal = _reseau(graine)
    tronc = next(v for v in reseau if v[0, 3] == 0)
    assert abs(tronc[0, 1]) > 0.25                                   # racine inclinée d'un côté
    milieu = tronc[(tronc[:, 0] > 0.3 * 12.0) & (tronc[:, 0] < 0.6 * 12.0)]
    assert len(milieu) and np.median(np.abs(milieu[:, 1])) < 0.3     # ≈ ligne médiane (< 17°)
    a_div = [j[5] for j in journal if j[0] == "dorsale"]
    assert len(a_div) == 1 and a_div[0] > 0.6 * 12.0                 # division près du gland
    _, journal2 = _reseau(graine, veines_dorsale_double=True)
    a_div2 = [j[5] for j in journal2 if j[0] == "dorsale"]
    assert len(a_div2) == 1 and a_div2[0] < 0.45 * 12.0              # variante : près de la base


def test_veines_relief_et_desactivation():
    p = P.Parametres()
    v = construire_modele(p).pieces["verge"].attributs["veine"]
    assert v.max() > 0.3
    p.details.veines = False
    v0 = construire_modele(p).pieces["verge"].attributs.get("veine")
    assert v0 is None or np.all(v0 == 0)


def test_migration_format_2():
    groupes = {"details": {"veines_nombre": 3, "veines_largeur": 0.3}}
    g, rq = P.migrer_format_2(groupes)
    assert g["details"]["veines"] is True and g["details"]["veines_laterales"] == 1
    assert g["details"]["veines_calibre"] == pytest.approx(0.36)
    assert "veines_nombre" not in g["details"] and rq
    g, _ = P.migrer_format_2({"details": {"veines_nombre": 0}})
    assert g["details"]["veines"] is False


# --------------------------------------------------------------------------- longueur mesurée
def test_longueur_a_la_regle():
    p = P.Parametres()
    m = construire_modele(p)
    me = m.mesures
    regle = me["Longueur à la règle (pubis → pointe)"]
    assert 0.85 * me["Longueur totale (axe)"] < regle < me["Longueur dorsale (surface)"]
    assert me["Longueur os pressé (règle enfoncée jusqu'à l'os)"] == pytest.approx(regle + p.socle.coussinet)
    r = m.reperes["regle_dorsale"]
    assert np.linalg.norm(r["direction"]) == pytest.approx(1.0)
    # une verge courbée mesure moins à la règle, à longueur d'axe égale
    p.axe.flexion_distale = 30.0
    m2 = construire_modele(p)
    assert m2.mesures["Longueur totale (axe)"] == pytest.approx(me["Longueur totale (axe)"])
    assert m2.mesures["Longueur à la règle (pubis → pointe)"] < regle - 0.3


# --------------------------------------------------------------------------- rendu de peau
def test_couleurs_peau_et_veines():
    from modeleur.rendu import peau
    from modeleur.rendu.scene import Materiau
    piece = construire_modele(P.Parametres()).pieces["verge"]
    c1 = peau.couleurs("verge", piece, Materiau(teinte_veines=1.0))
    c0 = peau.couleurs("verge", piece, Materiau(teinte_veines=0.0))
    assert c1.dtype == np.uint8 and c1.shape == (piece.nb_sommets, 3)
    sur_veine = piece.attributs["veine"] > 0.5
    assert sur_veine.any()
    assert c1[sur_veine, 0].astype(int).mean() < c0[sur_veine, 0].astype(int).mean() - 10


def test_shader_de_peau_compile(tmp_path):
    """Le GLSL injecté compile pour chaque préréglage d'éclairage (VTK n'échoue pas
    bruyamment : on lit son journal)."""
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
        for prereglage in ("Studio", "Face", "Rasante", "Contre-jour", "Kit VTK"):
            pl = pv.Plotter(off_screen=True, window_size=(200, 200))
            sc = Scene(pl)
            sc.afficher(m)
            sc.appliquer_eclairage(rendre=False, prereglage=prereglage)
            img = pl.screenshot(None, return_img=True)
            pl.close()
            assert img.std() > 5
    finally:
        vtk.vtkOutputWindow.SetInstance(ancien)
    texte = journal.read_text(errors="replace") if journal.exists() else ""
    assert "error" not in texte.lower(), texte[:2000]


def test_rendu_muqueuses_et_creux():
    """Étape 5 : muqueuse humide sur le gland, creux assombris, sans effet si réglés à 0."""
    from modeleur.geometrie.verge import GLAND, TIGE
    from modeleur.rendu import peau
    from modeleur.rendu.scene import Materiau
    m = construire_modele(P.Parametres())
    v = m.pieces["verge"]
    reg = v.attributs["region"]
    h = peau.humide("verge", v)
    assert h[reg == GLAND].mean() > 0.8 and h[reg == TIGE].max() < 0.3
    assert not peau.humide("scrotum", construire_modele(_separes()).pieces["scrotum"]).any()
    assert h[v.attributs["poids_scrotum"] > 0.99].max() == 0.0          # peau unique : sac sec
    sans = peau.couleurs("verge", v, Materiau(occlusion=0.0)).astype(float)
    avec = peau.couleurs("verge", v, Materiau(occlusion=1.0)).astype(float)
    assert (avec <= sans + 1).all()                       # l'occlusion ne fait qu'assombrir
    sombre = (sans - avec).sum(axis=1)
    # quelques creux nets ; la tige, presque plate, reste en majorité peu touchée
    assert sombre.max() > 10
    assert np.median(sombre[reg == TIGE]) < np.percentile(sombre, 95)
