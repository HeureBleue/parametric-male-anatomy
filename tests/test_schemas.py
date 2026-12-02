"""Onglet « Schémas » et rangement des réglages : chaque réglage est rangé une fois, chaque
planche se dessine pour tous les préréglages et aux bornes, sans erreur."""
import os
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from modeleur import parametres as P
from modeleur.fichiers.parametres_json import charger
from modeleur.interface.organisation import verifier
from modeleur.interface.schemas import PLANCHES, PanneauSchemas, dessiner_planche, planche_de

RACINE = Path(__file__).resolve().parents[1]


def test_rangement_complet():
    manquantes, en_trop, doublons = verifier()
    assert not manquantes and not en_trop and not doublons


def test_plus_de_hors_schema():
    for g in P.GROUPES:
        assert "hors schéma" not in P.GROUPES[g].TITRE
        for m in P.definitions(g):
            assert "hors schéma" not in m["libelle"]


def test_chaque_cote_est_dessinee():
    """Tout réglage qui porte un repère de schéma est coté sur une planche."""
    for g in P.GROUPES:
        for m in P.definitions(g):
            if m.get("cote"):
                pl = planche_de((g, m["nom"]))
                assert pl is not None, (g, m["nom"])
                d = dessiner_planche(pl, P.Parametres())
                assert (g, m["nom"]) in {c.cle for c in d.cotes}, (pl.code, g, m["nom"])


def _jeux():
    yield "defaut", P.Parametres()
    for f in sorted((RACINE / "prereglages").glob("*.json")):
        yield f.stem, charger(f)[0]
    for borne in ("mini", "maxi"):
        p = P.Parametres()
        for g in P.GROUPES:
            for m in P.definitions(g):
                if m["type"] != "bool":
                    p.ecrire(g, m["nom"], m[borne])
        yield borne, p


@pytest.mark.parametrize("planche", PLANCHES, ids=lambda pl: pl.code)
def test_planches_robustes(planche):
    for nom, p in _jeux():
        d = dessiner_planche(planche, p)
        pts = d.points()
        assert np.isfinite(pts).all(), (planche.code, nom)


def test_panneau_suit_le_survol():
    app = QApplication.instance() or QApplication([])
    w = PanneauSchemas()
    w.resize(500, 700)
    w.show()
    app.processEvents()
    w.montrer("gland", "v_frein")
    assert w.planche.code == "E" and w.toile.actif == ("gland", "v_frein")
    w.montrer("", "")
    assert w.toile.actif is None
    img = w.toile.grab()
    assert not img.isNull()
    w.close()
