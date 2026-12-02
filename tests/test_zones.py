"""Zones de couleur de la peau (rendu/zones.py, donnees/zones_couleur.json)."""
from dataclasses import asdict

import numpy as np
import pytest

from modeleur import parametres as P
from modeleur.geometrie import construire_modele
from modeleur.geometrie import verge as V
from modeleur.rendu import peau
from modeleur.rendu import zones as Z
from modeleur.rendu.scene import Materiau


@pytest.fixture(scope="module")
def circoncis():
    p = P.Parametres()
    p.prepuce.present = False
    return construire_modele(p).pieces["verge"]


def test_nettete_extremes():
    d = np.linspace(-2, 2, 401)
    franc = Z.masque_depuis_distance(d, 1.0)
    doux = Z.masque_depuis_distance(d, 0.0)
    assert franc[d < -0.02].max() == 0 and franc[d > 0.02].min() == 1       # coupure franche
    assert 0.2 < doux[np.argmin(abs(d + 0.6))] < 0.5                        # long dégradé
    assert np.all(np.diff(doux) >= 0) and doux[200] == pytest.approx(0.5)
    # la largeur décroît avec la netteté
    larg = [Z.largeur_degrade(n) for n in np.linspace(0, 1, 11)]
    assert np.all(np.diff(larg) < 0)


def test_attribut_avant_sillon(circoncis):
    a, reg = circoncis.attributs["avant_sillon"], circoncis.attributs["region"]
    assert np.median(a[reg == V.TIGE]) > 1 and np.median(a[reg == V.GLAND]) < -0.5
    assert abs(np.median(a[reg == V.SILLON])) < 0.3
    assert np.all(a[reg == V.SCROTUM] > 50)                  # poche du scrotum : loin du sillon


def test_zones_a_leur_place(circoncis):
    mt = Materiau()
    ms = Z.masques("verge", circoncis, mt, peau.lisseur(circoncis), force=False)
    reg = circoncis.attributs["region"]
    assert ms["gland"][reg == V.GLAND].mean() > 0.9 and ms["gland"][reg == V.TIGE].mean() < 0.05
    assert ms["scrotum"][reg == V.SCROTUM].mean() > 0.9 and ms["scrotum"][reg == V.TIGE].mean() < 0.05
    assert ms["bande"][reg == V.SILLON].mean() > 0.3 and ms["bande"][reg == V.SOCLE].max() == 0
    # raphé : fine ligne médiane ventrale (tige) et sur le scrotum
    x = circoncis.points[:, 0]
    sac = reg == V.SCROTUM
    assert ms["raphe"][sac & (abs(x) < 0.05)].mean() > 0.6 and ms["raphe"][sac & (abs(x) > 1)].max() < 0.01
    assert ms["plis"].max() <= ms["scrotum"].max() + 1e-9         # « dans » le scrotum


def test_emplacement_et_couleur_du_dessous(circoncis):
    """Une zone sur un nouvel emplacement change sa couleur ; « couleur du dessous » (0) ne
    change rien ; seule la zone touchée change."""
    mt = Materiau()
    ref = peau.couleurs("verge", circoncis, mt).astype(int)
    mt.emplacements_sup = mt.emplacements_sup + ["#202020"]
    assert np.array_equal(peau.couleurs("verge", circoncis, mt), ref)      # emplacement non utilisé
    mt.zones = {"bande": 5}
    mt.nettete = {"bande": 1.0}
    c = peau.couleurs("verge", circoncis, mt).astype(int)
    reg, a = circoncis.attributs["region"], circoncis.attributs["avant_sillon"]
    dans = (reg == V.TIGE) & (a > 0.2) & (a < 0.6)
    loin = (reg == V.TIGE) & (a > 3)
    assert (ref[dans] - c[dans]).mean() > 60                  # bande nettement plus sombre
    assert np.array_equal(c[loin], ref[loin])                 # le reste ne bouge pas
    mt.zones = {"bande": 0}
    assert np.array_equal(peau.couleurs("verge", circoncis, mt), ref)


def test_emplacement_derive():
    mt = Materiau()
    assert Z.emplacement_auto(mt, 4)
    attendu = Z._hex(mt.scrotum) * np.array(Z.emplacements_de_base()[3]["derive"]["facteur"])
    assert np.allclose(Z._hex(Z.couleur_emplacement(mt, 4)), attendu, atol=0.6)
    avant = Z.couleur_emplacement(mt, 4)
    mt.scrotum = "#808080"                                    # suit sa couleur d'origine
    assert Z.couleur_emplacement(mt, 4) != avant and Z.emplacement_auto(mt, 4)
    mt.emplacements_sup = ["#123456"]
    assert Z.couleur_emplacement(mt, 4) == "#123456" and not Z.emplacement_auto(mt, 4)


def test_ancien_materiau_compatible():
    """Un matériau enregistré avant les zones (sans leurs champs) se relit tel quel."""
    ancien = {k: v for k, v in asdict(Materiau()).items() if k not in ("emplacements_sup", "zones", "nettete")}
    mt = Materiau(**ancien)
    assert mt.zones == {} and mt.nettete == {} and Z.nombre_emplacements(mt) == 4
    assert all(Z.emplacement_de(mt, z) == Z.zone(z)["emplacement"] for z in Z.ids())


def test_apercu_des_zones(circoncis):
    mt = Materiau()
    c = Z.apercu("verge", circoncis, mt, peau.lisseur(circoncis))
    reg = circoncis.attributs["region"]
    assert np.allclose(c[reg == V.SCROTUM].mean(axis=0), Z._hex(Z.zone("scrotum")["repere"]), atol=40)
    s = Z.apercu("verge", circoncis, mt, None, fausses_couleurs=False, survol="gland",
                 base=peau.couleurs("verge", circoncis, mt))
    assert np.abs(s[reg == V.GLAND].astype(float).mean(axis=0) - Z.SURLIGNAGE).max() < 60
