"""Apparence de l'application : thème (sombre / clair), taille du texte, échelle.

Les couleurs propres au programme (en-têtes de section, textes d'aide, alertes) passent
par une feuille de style globale régénérée à chaque changement : on change le thème ou la
taille du texte sans relancer. L'échelle de l'interface (QT_SCALE_FACTOR) et la langue,
elles, sont lues au lancement.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QLocale, QSettings
from PySide6.QtGui import QColor, QFont, QPalette

THEMES = ("sombre", "clair")
TAILLE_DEFAUT = 10
ECHELLES = (1.0, 1.25, 1.5, 1.75, 2.0)


@dataclass(frozen=True)
class Couleurs:
    fond: str
    base: str
    texte: str
    bouton: str
    bulle: str
    surlignage: str
    entete: str        # en-têtes des sections repliables
    aide: str          # petits textes d'explication
    alerte: str        # remarques de la barre d'état
    desactive: str
    bord: str = "#3c4148"      # contour des sections et des onglets en pastille
    accent: str = "#4f86e0"    # soulignement de l'onglet actif (bleu de l'axe Z)


COULEURS = {
    "sombre": Couleurs("#282b30", "#1e2024", "#e1e3e6", "#34383e", "#32353a", "#cd785f",
                       "#33373d", "#9aa0a6", "#f0b429", "#787878"),
    "clair": Couleurs("#eef0f2", "#ffffff", "#1d2024", "#e2e5e9", "#fffbe6", "#c4613f",
                      "#d9dde2", "#5f6670", "#a35f00", "#9a9a9a", "#c9ced5", "#2f6fd0"),
}


@dataclass
class Apparence:
    """Réglages d'apparence enregistrés dans config.ini (section « interface »)."""
    langue: str = "en"
    theme: str = "sombre"
    taille_texte: int = TAILLE_DEFAUT
    echelle: float = 1.0

    @classmethod
    def lire(cls, reglages: QSettings) -> "Apparence":
        a = cls()
        a.langue = str(reglages.value("interface/langue", a.langue))
        theme = str(reglages.value("interface/theme", a.theme))
        a.theme = theme if theme in THEMES else "sombre"
        try:
            a.taille_texte = max(7, min(24, int(reglages.value("interface/taille_texte", a.taille_texte))))
        except (TypeError, ValueError):
            pass
        try:
            e = float(reglages.value("interface/echelle", a.echelle))
            a.echelle = e if 0.5 <= e <= 3.0 else 1.0
        except (TypeError, ValueError):
            pass
        return a


def couleurs(theme: str) -> Couleurs:
    return COULEURS.get(theme, COULEURS["sombre"])


def appliquer_theme(app, theme: str):
    c = couleurs(theme)
    app.setStyle("Fusion")
    p = QPalette()
    texte = QColor(c.texte)
    p.setColor(QPalette.Window, QColor(c.fond))
    p.setColor(QPalette.WindowText, texte)
    p.setColor(QPalette.Base, QColor(c.base))
    p.setColor(QPalette.AlternateBase, QColor(c.fond))
    p.setColor(QPalette.ToolTipBase, QColor(c.bulle))
    p.setColor(QPalette.ToolTipText, texte)
    p.setColor(QPalette.Text, texte)
    p.setColor(QPalette.Button, QColor(c.bouton))
    p.setColor(QPalette.ButtonText, texte)
    p.setColor(QPalette.Highlight, QColor(c.surlignage))
    p.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.PlaceholderText, QColor(c.aide))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(c.desactive))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(c.desactive))
    p.setColor(QPalette.Disabled, QPalette.WindowText, QColor(c.desactive))
    app.setPalette(p)


def feuille_de_style(theme: str, taille: int) -> str:
    c = couleurs(theme)
    petite = max(6, taille - 1)
    return (f"QLabel#aide {{ color: {c.aide}; font-size: {petite}pt; }}\n"
            f"QLabel#alerte {{ color: {c.alerte}; }}\n"
            # sections repliables : cartes à bords arrondis
            f"QWidget#section {{ border: 1px solid {c.bord}; border-radius: 6px; }}\n"
            f"QWidget#ligne_section {{ background: transparent; }}\n"
            f"QToolButton#entete_section {{ font-weight: bold; padding: 5px; border: none; "
            f"background: transparent; text-align: left; }}\n"
            # familles (Forme, Peau & physique, Apparence) et panneaux Schémas / Mesures :
            # onglets soulignés de bleu
            f"QTabWidget#familles > QTabBar::tab, QMainWindow > QTabBar::tab {{ background: transparent; "
            f"border: none; border-bottom: 2px solid transparent; padding: 6px 12px; color: {c.aide}; }}\n"
            f"QTabWidget#familles > QTabBar::tab:selected, QMainWindow > QTabBar::tab:selected {{ "
            f"color: {c.texte}; font-weight: bold; border-bottom: 2px solid {c.accent}; }}\n"
            f"QTabWidget#familles > QTabBar::tab:hover, QMainWindow > QTabBar::tab:hover {{ color: {c.texte}; }}\n"
            # onglets d'une famille : pastilles arrondies
            f"QTabWidget#onglets_reglages > QTabBar::tab {{ background: transparent; color: {c.aide}; "
            f"border: 1px solid {c.bord}; border-radius: 5px; padding: 3px 9px; margin: 3px 4px 4px 0; }}\n"
            f"QTabWidget#onglets_reglages > QTabBar::tab:selected {{ background: {c.bouton}; color: {c.texte}; "
            f"border-color: {c.aide}; }}\n"
            f"QTabWidget#onglets_reglages > QTabBar::tab:hover {{ color: {c.texte}; }}\n"
            f"QTabWidget#onglets_reglages > QTabBar::tab:disabled {{ color: {c.desactive}; }}\n"
            f"QTabWidget#onglets_reglages::pane, QTabWidget#familles::pane {{ border: none; }}\n"
            f"QLineEdit#recherche {{ border: 1px solid {c.bord}; border-radius: 5px; padding: 4px 6px; "
            f"background: {c.base}; }}\n"
            f"QLineEdit#recherche:focus {{ border-color: {c.accent}; }}\n")


def appliquer(app, theme: str, taille: int):
    """Applique thème et taille du texte à toute l'application (sans relancer)."""
    appliquer_theme(app, theme)
    police = QFont(app.font())
    police.setPointSize(int(taille))
    app.setFont(police)
    app.setStyleSheet(feuille_de_style(theme, taille))
    app.setProperty("theme_modeleur", theme)


def definir_locale(langue: str):
    """Nombres affichés à l'anglaise (0.55) ou à la française (0,55) selon la langue."""
    if langue == "fr":
        QLocale.setDefault(QLocale(QLocale.French, QLocale.France))
    else:
        QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
