"""Fichiers de données (dossier donnees/) : lisibles et cohérents avec le code qui les utilise."""
import re

from modeleur import comparaison as CP
from modeleur import donnees
from modeleur.fichiers import favoris as FV
from modeleur.rendu.objets import FORMES
from modeleur.rendu.scene import MATERIAUX, Materiau

COULEUR = re.compile(r"^#[0-9a-fA-F]{6}$")


def test_fichiers_presents():
    for nom in ("prenoms.txt", "materiaux.json", "comparaison.json", "zones_couleur.json"):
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


def test_zones_couleur():
    """Zones : types connus (on calcule leur distance), identifiants uniques, « dans » vers une
    zone peinte avant, emplacements et champs du matériau existants, couleurs valides."""
    import numpy as np
    from modeleur.geometrie import construire_modele
    from modeleur import parametres as P
    from modeleur.rendu import zones as Z
    d = donnees.lire_json("zones_couleur.json")
    champs = set(Materiau.__dataclass_fields__)
    base = d["emplacements"]
    assert [e.get("champ") for e in base[:3]] == ["peau", "gland", "scrotum"]
    for i, e in enumerate(base):
        assert ("champ" in e) != ("derive" in e) and e.get("champ", "peau") in champs
        if "derive" in e:
            assert 1 <= e["derive"]["de"] <= i and len(e["derive"]["facteur"]) == 3
    ids = [z["id"] for z in d["zones"]]
    assert len(set(ids)) == len(ids) and d["zones"][0]["type"] == "partout"
    piece = construire_modele(P.Parametres()).pieces["verge"]
    for i, z in enumerate(d["zones"]):
        assert COULEUR.match(z["repere"]) and 0 <= z["nettete"] <= 1, z["id"]
        assert 0 <= z["emplacement"] <= len(base), z["id"]
        assert z.get("dans") in (None, *ids[:i]), z["id"]
        assert z.get("force") in (None, *champs), z["id"]
        assert np.isfinite(Z.distance(z, "verge", piece)).all(), z["id"]   # type connu
