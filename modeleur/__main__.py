"""Lancement : python -m modeleur [fichier.json]"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")   # pyvistaqt passe par qtpy


ICONE = Path(__file__).resolve().parent / "ressources" / "icone.png"


def _sans_console():
    """Lancé par pythonw (raccourci, MODELEUR_3D.bat) : pas de console, sys.stdout et
    sys.stderr valent None ; les bibliothèques qui y écrivent écrivent alors dans le vide."""
    for nom in ("stdout", "stderr"):
        if getattr(sys, nom) is None:
            setattr(sys, nom, open(os.devnull, "w", encoding="utf-8"))


def _erreur_au_lancement(exc):
    """Sans console, une erreur au démarrage serait invisible : boîte de message Windows."""
    logging.exception("Échec au lancement")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None, f"{type(exc).__name__} : {exc}\n\nDétails dans journal.log.", "Modeleur anatomique 3D", 0x10)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    racine = Path(__file__).resolve().parents[1]
    logging.basicConfig(filename=racine / "journal.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    _sans_console()
    if sys.platform == "win32":
        # barre des tâches : l'icône de l'application, pas celle de Python
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("modeleur3d.application")
    try:
        return _lancer(argv, racine)
    except Exception as exc:
        _erreur_au_lancement(exc)
        return 1


def _lancer(argv, racine):
    from PySide6.QtCore import QSettings

    from .i18n import definir_langue, tr
    from .interface import apparence
    # langue et échelle : lues avant de construire l'interface (elles ne changent qu'au relancement)
    reglages = QSettings(str(racine / "config.ini"), QSettings.IniFormat)
    app_reglages = apparence.Apparence.lire(reglages)
    definir_langue(app_reglages.langue)
    apparence.definir_locale(app_reglages.langue)      # séparateur décimal des champs numériques
    if app_reglages.echelle != 1.0 and "QT_SCALE_FACTOR" not in os.environ:
        os.environ["QT_SCALE_FACTOR"] = f"{app_reglages.echelle:g}"
    del reglages                              # la fenêtre ouvre son propre accès à config.ini

    from PySide6.QtWidgets import QApplication
    app = QApplication(argv)
    app.setApplicationName(tr("Modeleur anatomique 3D"))
    from PySide6.QtGui import QIcon
    app.setWindowIcon(QIcon(str(ICONE)))
    apparence.appliquer(app, app_reglages.theme, app_reglages.taille_texte)
    from .interface.fenetre import FenetrePrincipale
    fen = FenetrePrincipale()
    fen.show()
    fichiers = [a for a in argv[1:] if a.lower().endswith(".json")]
    if fichiers:
        fen.ouvrir(fichiers[0])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
