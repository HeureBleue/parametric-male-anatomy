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
