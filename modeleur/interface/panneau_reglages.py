"""Onglet « Réglages » : langue, apparence et comportement de l'application.

Tout est enregistré dans config.ini (section « interface ») au moment du changement.
Le thème et la taille du texte s'appliquent tout de suite ; la langue et l'échelle de
l'interface au prochain lancement (bouton « Redémarrer maintenant »).
"""
from __future__ import annotations

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from ..i18n import LANGUES, langue, tr
from .apparence import ECHELLES, TAILLE_DEFAUT, THEMES, Apparence


def _aide(texte):
    lab = QLabel(texte)
    lab.setObjectName("aide")
    lab.setWordWrap(True)
    return lab


class PanneauReglages(QScrollArea):
    """Réglages de l'application (pas du modèle)."""
    apparenceChangee = Signal(str, int)       # thème, taille du texte
    apercuChange = Signal(bool)
    suivreChange = Signal(bool)
    confirmationChangee = Signal(bool)
    dispositionDemandee = Signal()
    redemarrageDemande = Signal()

    def __init__(self, reglages: QSettings, parent=None):
        super().__init__(parent)
        self.reglages = reglages
        self.apparence = Apparence.lire(reglages)
        # langue et échelle en service (lues au lancement) : comparées aux choix pour l'avis
        self._langue_active = langue()
        self._echelle_active = self.apparence.echelle

        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)

        # ---------------------------------------------------------- langue
        g = QGroupBox(tr("Langue"))
        f = QFormLayout(g)
        self.langue = QComboBox()
        for code, nom in LANGUES.items():
            self.langue.addItem(nom, code)
        self.langue.setCurrentIndex(max(0, self.langue.findData(self.apparence.langue)))
        self.langue.currentIndexChanged.connect(self._sur_langue)
        f.addRow(tr("Langue de l'interface"), self.langue)
        lay.addWidget(g)

        # ---------------------------------------------------------- affichage
        g = QGroupBox(tr("Affichage"))
        f = QFormLayout(g)
        f.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.theme = QComboBox()
        for t in THEMES:
            self.theme.addItem(tr({"sombre": "Sombre", "clair": "Clair"}[t]), t)
        self.theme.setCurrentIndex(max(0, self.theme.findData(self.apparence.theme)))
        self.theme.currentIndexChanged.connect(self._sur_apparence)
        f.addRow(tr("Thème"), self.theme)

        ligne = QHBoxLayout()
        self.taille = QSpinBox()
        self.taille.setRange(7, 24)
        self.taille.setSuffix(" pt")
        self.taille.setValue(self.apparence.taille_texte)
        self.taille.valueChanged.connect(self._sur_apparence)
        raz = QPushButton("↺")
        raz.setFixedWidth(30)
        raz.setToolTip(tr("Valeur par défaut : {v}", v=f"{TAILLE_DEFAUT} pt"))
        raz.clicked.connect(lambda: self.taille.setValue(TAILLE_DEFAUT))
        ligne.addWidget(self.taille, 1)
        ligne.addWidget(raz)
        f.addRow(tr("Taille du texte"), ligne)

        self.echelle = QComboBox()
        for e in ECHELLES:
            self.echelle.addItem(f"{e * 100:.0f} %", e)
        i = self.echelle.findData(self.apparence.echelle)
        if i < 0:
            self.echelle.addItem(f"{self.apparence.echelle * 100:.0f} %", self.apparence.echelle)
            i = self.echelle.count() - 1
        self.echelle.setCurrentIndex(i)
        self.echelle.currentIndexChanged.connect(self._sur_echelle)
        f.addRow(tr("Échelle de l'interface"), self.echelle)
        f.addRow(_aide(tr("L'échelle agrandit toute l'interface (boutons, icônes, texte) : utile sur un "
                          "écran à haute densité. Elle s'applique au prochain lancement.")))
        lay.addWidget(g)

        # ---------------------------------------------------------- comportement
        g = QGroupBox(tr("Comportement"))
        v = QVBoxLayout(g)
        self.apercu = QCheckBox(tr("Aperçu allégé pendant le glissement"))
        self.apercu.setToolTip(tr("Pendant qu'on fait glisser un curseur, le modèle est recalculé à "
                                  "résolution réduite pour rester fluide, puis en pleine résolution au relâchement."))
        self.apercu.setChecked(self._bool("interface/apercu_glissement", True))
        self.apercu.toggled.connect(lambda b: self._ecrire("interface/apercu_glissement", b, self.apercuChange))
        v.addWidget(self.apercu)
        self.suivre = QCheckBox(tr("Schémas : suivre le réglage survolé"))
        self.suivre.setToolTip(tr("Au survol d'un réglage dans le panneau des paramètres, affiche sa planche "
                                  "et met sa cote en évidence"))
        self.suivre.setChecked(self._bool("interface/schemas_suivre", True))
        self.suivre.toggled.connect(lambda b: self._ecrire("interface/schemas_suivre", b, self.suivreChange))
        v.addWidget(self.suivre)
        self.confirmer = QCheckBox(tr("Demander avant d'abandonner des modifications non enregistrées"))
        self.confirmer.setChecked(self._bool("interface/confirmer_abandon", True))
        self.confirmer.toggled.connect(
            lambda b: self._ecrire("interface/confirmer_abandon", b, self.confirmationChangee))
        v.addWidget(self.confirmer)
        lay.addWidget(g)

        # ---------------------------------------------------------- fenêtre
        g = QGroupBox(tr("Fenêtre"))
        v = QVBoxLayout(g)
        b = QPushButton(tr("Rétablir la disposition des panneaux"))
        b.setToolTip(tr("Remet les panneaux et la barre des vues à leur place d'origine"))
        b.clicked.connect(self.dispositionDemandee)
        v.addWidget(b)
        lay.addWidget(g)

        # ---------------------------------------------------------- avis de redémarrage
        self.avis = QWidget()
        h = QVBoxLayout(self.avis)
        h.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(tr("Le changement de langue ou d'échelle prend effet au redémarrage."))
        lab.setObjectName("alerte")
        lab.setWordWrap(True)
        h.addWidget(lab)
        self.bouton_redemarrer = QPushButton(tr("Redémarrer maintenant"))
        self.bouton_redemarrer.clicked.connect(self.redemarrageDemande)
        h.addWidget(self.bouton_redemarrer)
        lay.addWidget(self.avis)
        lay.addStretch(1)
        self.setWidget(w)
        self._maj_avis()

    # ------------------------------------------------------------------ lecture / écriture
    def _bool(self, cle, defaut):
        v = self.reglages.value(cle, defaut)
        return v if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes", "oui")

    def _ecrire(self, cle, valeur, signal):
        self.reglages.setValue(cle, valeur)
        signal.emit(valeur)

    def _sur_langue(self, _i):
        self.apparence.langue = self.langue.currentData()
        self.reglages.setValue("interface/langue", self.apparence.langue)
        self._maj_avis()

    def _sur_echelle(self, _i):
        self.apparence.echelle = float(self.echelle.currentData())
        self.reglages.setValue("interface/echelle", self.apparence.echelle)
        self._maj_avis()

    def _sur_apparence(self, *_):
        self.apparence.theme = self.theme.currentData()
        self.apparence.taille_texte = self.taille.value()
        self.reglages.setValue("interface/theme", self.apparence.theme)
        self.reglages.setValue("interface/taille_texte", self.apparence.taille_texte)
        self.apparenceChangee.emit(self.apparence.theme, self.apparence.taille_texte)

    def redemarrage_necessaire(self) -> bool:
        return (self.apparence.langue != self._langue_active
                or abs(self.apparence.echelle - self._echelle_active) > 1e-6)

    def _maj_avis(self):
        self.avis.setVisible(self.redemarrage_necessaire())
