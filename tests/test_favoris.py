"""Favoris : enregistrement, liste, renommage, mise à jour, suppression (sans interface)."""
import json

import numpy as np

from modeleur import parametres as P
from modeleur.fichiers import favoris as FV
from modeleur.fichiers import parametres_json


def test_cycle_complet(tmp_path):
    p = P.Parametres()
    p.axe.longueur_proximale = 6.0
    p.details.veines_graine = 42
    mesures = {"Longueur à la règle (pubis → pointe)": 15.2, "Autre": 1.0}
    image = np.zeros((300, 500, 3), dtype=np.uint8)
    image[:, 200:300] = 255
    assert FV.nom_libre(tmp_path) == "Favori 1"
    a = FV.ajouter(tmp_path, "Mon modèle / été", p, {"peau": "#c48c6c"}, mesures, image)
    b = FV.ajouter(tmp_path, "Favori 1", P.Parametres())
    assert a.vignette.exists() and not b.vignette.exists()
    assert FV.nom_libre(tmp_path) == "Favori 2"
    liste = FV.lister(tmp_path)
    assert [f.nom for f in liste] == ["Favori 1", "Mon modèle / été"]          # plus récent d'abord
    assert liste[1].mesures == {"Longueur à la règle (pubis → pointe)": 15.2}

    params, materiau, remarques = FV.charger(liste[1])
    assert not remarques
    assert params.axe.longueur_proximale == 6.0 and params.details.veines_graine == 42
    assert materiau == {"peau": "#c48c6c"}
    # le fichier reste un fichier de paramètres ordinaire (Fichier › Ouvrir)
    p2, scene, rq = parametres_json.charger(a.chemin)
    assert p2.vers_dict() == p.vers_dict() and not rq

    a2 = FV.renommer(a, "Renommé")
    assert json.loads(a.chemin.read_text(encoding="utf-8"))["nom"] == "Renommé" and a2.chemin == a.chemin
    p.axe.longueur_proximale = 3.0
    a3 = FV.remplacer(a2, p, None, {}, image)
    assert a3.nom == "Renommé" and FV.charger(a3)[0].axe.longueur_proximale == 3.0
    FV.supprimer(a3)
    assert not a3.chemin.exists() and not a3.vignette.exists()
    assert [f.nom for f in FV.lister(tmp_path)] == ["Favori 1"]


def test_fichiers_illisibles_ignores(tmp_path):
    (tmp_path / "fav_casse.json").write_text("{pas du json", encoding="utf-8")
    FV.ajouter(tmp_path, "Bon", P.Parametres())
    assert [f.nom for f in FV.lister(tmp_path)] == ["Bon"]
    assert FV.lister(tmp_path / "absent") == []


def test_nom_aleatoire(tmp_path):
    import random
    rng = random.Random(1)
    noms = set()
    for _ in range(5):
        nom = FV.nom_aleatoire(tmp_path, rng)
        assert nom in FV.PRENOMS and nom not in noms
        fav = FV.ajouter(tmp_path, nom, P.Parametres())
        assert FV._slug(nom) in fav.chemin.name
        noms.add(nom)
    for n in FV.PRENOMS:                 # tous pris : un numéro est ajouté
        if n not in noms:
            FV.ajouter(tmp_path, n, P.Parametres())
    assert FV.nom_aleatoire(tmp_path, rng).split(" ")[-1].isdigit()
