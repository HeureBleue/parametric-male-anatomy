"""Langue de l'interface : anglais par défaut, français sur demande, tables complètes."""
import ast
import string
from pathlib import Path

import pytest

from modeleur import i18n
from modeleur import parametres as P
from modeleur.i18n import tr
from modeleur.traductions.en import REGLAGES, TEXTES

RACINE = Path(__file__).resolve().parents[1]


def _champs(s):
    return {f for _, f, _, _ in string.Formatter().parse(s) if f}


@pytest.fixture
def francais():
    i18n.definir_langue("fr")
    yield
    i18n.definir_langue("en")


def test_anglais_par_defaut():
    assert i18n.DEFAUT == "en" and i18n.langue() == "en"
    assert tr("Paramètres du modèle") == "Model settings"
    assert P.definition("axe", "longueur_proximale")["libelle"] == "Proximal length"
    assert P.titre_groupe("prepuce") == "Foreskin"


def test_francais_sur_demande(francais):
    assert tr("Paramètres du modèle") == "Paramètres du modèle"
    assert tr("Ouvrir {nom}", nom="a.json") == "Ouvrir a.json"
    m = P.definition("axe", "longueur_proximale")
    assert m["libelle"] == "Longueur proximale" and m["aide"].startswith("Distance, le long")
    assert P.titre_groupe("prepuce") == "Prépuce"


def test_langue_inconnue_donne_l_anglais():
    assert i18n.definir_langue("xx") == "en"
    assert i18n.definir_langue(None) == "en"


def test_tous_les_reglages_traduits():
    """Chaque réglage a un libellé anglais, et une aide anglaise quand il en a une en français."""
    attendues = {f"{g}.{f.name}": f for g in P.GROUPES for f in P.fields(P.GROUPES[g])}
    assert set(REGLAGES) == set(attendues)
    for cle, f in attendues.items():
        libelle, aide = REGLAGES[cle]
        assert libelle.strip(), cle
        assert bool(aide.strip()) == bool(f.metadata.get("aide", "").strip()), cle
    for g in P.GROUPES:
        assert P.GROUPES[g].TITRE in TEXTES, g


def test_textes_de_l_interface_traduits():
    """Tout texte littéral passé à tr() a sa traduction, avec les mêmes champs {…}."""
    manquants = []
    for f in (RACINE / "modeleur").rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("tr", "_tr") and n.args:
                a = n.args[0]
                textes = [a] if isinstance(a, ast.Constant) else (
                    [a.body, a.orelse] if isinstance(a, ast.IfExp) else [])
                for t in textes:
                    if isinstance(t, ast.Constant) and t.value not in TEXTES:
                        manquants.append((f.name, t.value))
    assert not manquants, manquants
    for k, v in TEXTES.items():
        assert _champs(k) == _champs(v), k


def test_table_sans_doublon():
    """Une clé écrite deux fois dans la table écraserait silencieusement la première."""
    src = (RACINE / "modeleur" / "traductions" / "en.py").read_text(encoding="utf-8")
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Dict):
            cles = [ast.literal_eval(k) for k in n.keys]
            assert len(cles) == len(set(cles))


def test_planches_et_rangement_traduits():
    from modeleur.interface import schemas as S
    from modeleur.interface.organisation import ONGLETS
    for pl in S.PLANCHES:
        assert pl.titre in TEXTES and pl.explication in TEXTES
    for titre, info, sections in ONGLETS:
        assert titre in TEXTES and info in TEXTES
        for t, _, _ in sections:
            assert t in TEXTES, t


def test_reglages_lus_au_lancement(tmp_path):
    from PySide6.QtCore import QSettings
    from modeleur.interface.apparence import Apparence
    ini = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    a = Apparence.lire(ini)
    assert (a.langue, a.theme, a.taille_texte, a.echelle) == ("en", "sombre", 10, 1.0)
    ini.setValue("interface/langue", "fr")
    ini.setValue("interface/theme", "bizarre")
    ini.setValue("interface/taille_texte", 99)
    ini.setValue("interface/echelle", "abc")
    a = Apparence.lire(ini)
    assert (a.langue, a.theme, a.taille_texte, a.echelle) == ("fr", "sombre", 24, 1.0)
