from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

from modeleur.fichiers.maillages import exporter_obj, exporter_stl
from modeleur.fichiers.parametres_json import charger
from modeleur.geometrie import construire_modele
from modeleur.geometrie.maillage import bilan_qualite
from modeleur.geometrie.verge import PREPUCE
from modeleur.parametres import Parametres


def test_reserve_de_peau_et_glissement():
    p = Parametres()
    p.scrotum.present = False
    p.prepuce.peau_continue = True
    p.axe.longueur_proximale = 2.5
    p.axe.longueur_intermediaire = 2.3
    longueur = 2.5 + 2.3 + p.axe.longueur_precoronale
    p.prepuce.longueur_peau = longueur
    tendue = construire_modele(p).pieces["verge"]
    p.prepuce.longueur_peau += 3
    relachee = construire_modele(p).pieces["verge"]

    def meridien(piece):
        a = piece.attributs
        dorsal = np.isclose(a["angle"], 0)
        avance = a["axial"][dorsal & (a["region"] == PREPUCE)].max()
        tige = dorsal & (a["axial"] > p.socle.rayon_raccord)
        x = p.socle.rayon_raccord + longueur * np.linspace(0.3, 0.6, 100)
        return avance, np.interp(x, a["axial"][tige], a["rayon"][tige])

    bord0, r0 = meridien(tendue)
    bord1, r1 = meridien(relachee)
    assert bord1 - bord0 == pytest.approx(1.5, abs=0.15)
    assert np.ptp(r1 - r0) > 0.04


@pytest.mark.parametrize("numero", ["02", "05"])
def test_enveloppe_continue_et_export(numero, tmp_path):
    dossier = Path(__file__).resolve().parents[1] / "prereglages"
    p = charger(next(dossier.glob(numero + "_*.json")))[0]
    p.scrotum.peau_unique = False
    classique = construire_modele(p)
    p.prepuce.peau_continue = True
    modele = construire_modele(p)
    piece = modele.pieces["verge"]
    assert piece.nom == "peau_continue", modele.remarques
    bilan = bilan_qualite(piece)
    assert bilan["fini"] and bilan["aretes_non_manifold"] == 0 and bilan["volume"] > 0
    tri = piece.triangles
    graphe = coo_matrix((np.ones(tri.size), (tri.ravel(), np.roll(tri, 1, axis=1).ravel())),
                        shape=(piece.nb_sommets, piece.nb_sommets))
    assert connected_components(graphe, directed=False)[0] == 1
    assert exporter_obj(tmp_path / "peau.obj", [piece])["faces"] == len(tri)
    assert exporter_stl(tmp_path / "peau.stl", [piece])["triangles"] == len(tri)
    p.prepuce.peau_continue = False
    retour = construire_modele(p)
    for nom in classique.pieces:
        assert np.array_equal(retour.pieces[nom].points, classique.pieces[nom].points)
