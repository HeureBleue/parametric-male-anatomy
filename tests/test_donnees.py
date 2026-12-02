"""Fichiers de données (dossier donnees/) : lisibles et cohérents avec le code qui les utilise."""
import re

from modeleur import comparaison as CP
from modeleur import donnees
from modeleur.fichiers import favoris as FV
from modeleur.rendu.objets import FORMES
from modeleur.rendu.scene import MATERIAUX, Materiau

COULEUR = re.compile(r"^#[0-9a-fA-F]{6}$")


def test_fichiers_presents():
    for nom in ("prenoms.txt", "materiaux.json", "comparaison.json"):
        assert donnees.chemin(nom).is_file(), nom


def test_prenoms():
    noms = FV.prenoms()
    assert len(noms) > 50 and all(n == n.strip() and not n.startswith("#") for n in noms)


def test_materiaux():
    brut = donnees.lire_json("materiaux.json")
    champs = set(Materiau.__dataclass_fields__)
    for nom, e in brut["materiaux"].items():
        assert e.get("base") in (None, *brut["bases"]), nom
        assert set(e) - {"base"} <= champs, (nom, set(e) - champs)   # pas de champ inconnu (faute de frappe)
    assert MATERIAUX and "Peau claire" in MATERIAUX
    for nom, m in MATERIAUX.items():
        Materiau(**m)                                     # tous les champs sont acceptés
        for k in ("peau", "gland", "scrotum"):
            assert COULEUR.match(m[k]), (nom, k)


def test_comparaison():
    assert CP.OBJETS and CP.REPERES
    for cle, o in CP.OBJETS.items():
        assert o.forme in FORMES, (cle, o.forme)
        assert COULEUR.match(o.couleur), cle
        assert min(o.longueur, o.largeur, o.epaisseur) > 0 and 0 < o.opacite <= 1, cle
    for r in CP.REPERES:
        assert r.grandeur in CP.GRANDEURS and r.valeur > 0, r
