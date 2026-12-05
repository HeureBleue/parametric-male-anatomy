"""Contact du maillage épaissi avec la surface du gland au-delà du sillon."""
import numpy as np
import pyvista as pv

from modeleur.geometrie import prepuce_physique as PP
from modeleur.geometrie.erection import appliquer_erection
from modeleur.geometrie.verge import construire_verge
from modeleur.parametres import Parametres


def test_contact_distal_apres_epaississement():
    p = Parametres()
    p.prepuce.couverture = 1.0
    p.prepuce.manipulation = 70
    p, _ = appliquer_erection(p)
    p.prepuce.present = False
    rv = construire_verge(p)
    X, ep, muq, phi = PP.simuler(p.prepuce, rv, rv, rv.axe)
    points, quads, _ = PP.maillage(X, ep, muq, phi, rv.axe)
    avant = points.copy()
    profil = rv.infos["profil"]
    PP.corriger_contact_distal(points, quads, X, profil.a_c0, rv.piece)

    nt, nphi = X.shape[:2]
    deplacement = (points - avant).reshape(2, nt, nphi, 3)
    np.testing.assert_allclose(deplacement[0], deplacement[1, ::-1], atol=1e-12)
    assert np.all(deplacement[:, :3] == 0)
    assert np.all(deplacement[:, -3:] == 0)

    distal = X[:, :, 2] >= profil.L - 0.5 * profil.Lg
    masque = np.concatenate([distal, distal[::-1]]).ravel()
    q = quads[masque[quads].all(axis=1)]
    assert len(q) > 0
    ids, inverse = np.unique(q.ravel(), return_inverse=True)
    peau = pv.PolyData.from_regular_faces(points[ids], inverse.reshape(-1, 4))
    gland = pv.PolyData.from_regular_faces(rv.piece.points, rv.piece.tous_triangles())
    assert peau.compute_implicit_distance(gland)["implicit_distance"].min() >= -1e-6
    assert peau.triangulate().collision(gland)[1] == 0


def test_manchon_sur_le_coeur():
    """Sur le cœur physique : la peau ne rentre pas dans le gland et, côté ventral, le manchon
    part au-dessus de la couture du sac (peau unique) au lieu de le recouvrir."""
    import pytest
    pytest.importorskip("warp")
    from modeleur.geometrie.modele import construire_modele
    from modeleur.geometrie.verge import PREPUCE

    vus = []
    origine = PP._debut_par_meridien

    def espion(rv, piece, phi):
        d = origine(rv, piece, phi)
        vus.append((phi, d))
        return d

    p = Parametres()
    p.prepuce.physique = True
    p.prepuce.couverture = 1.0
    PP._debut_par_meridien = espion
    try:
        m = construire_modele(p)
    finally:
        PP._debut_par_meridien = origine
        # le sac et la peau unique repartent de l'équilibre d'un modèle voisin : ne pas laisser
        # celui-ci influencer les tests suivants
        from modeleur.geometrie import peau_unique, scrotum
        peau_unique._CACHE.clear()
        scrotum._CACHE.clear()
    assert not m.remarques
    phi, debut = vus[-1]
    ventral = np.abs(phi - np.pi) < 0.3
    dorsal = (phi < 0.3) | (phi > 2 * np.pi - 0.3)
    assert debut[ventral].min() > debut[dorsal].max() + 0.5
    assert np.abs(np.diff(np.concatenate([debut, debut[:1]]))).max() < 0.6      # raccord sans marche

    piece = m.pieces["verge"]
    peau = piece.attributs["region"] == PREPUCE
    corps_q = piece.quads[~peau[piece.quads].any(axis=1)]
    corps = pv.PolyData.from_regular_faces(piece.points, corps_q)
    # rangées du maillage du manchon : face épithéliale (nt) puis face profonde (nt, à rebours) ;
    # les deux bouts (base, attache au sillon) sont enfouis dans le corps par construction
    i = np.nonzero(peau)[0]
    rang = (i - i[0]) // PP.N_PHI
    nt = (rang.max() + 1) // 2
    bout = np.minimum.reduce([rang, np.abs(rang - (nt - 1)), np.abs(rang - nt), 2 * nt - 1 - rang])
    P = piece.points[i[bout > 3]]
    d = pv.PolyData(P).compute_implicit_distance(corps.triangulate())["implicit_distance"]
    assert d.min() > -0.03
