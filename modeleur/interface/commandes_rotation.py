"""Petit panneau posé dans le coin de la vue 3D : axes de rotation libres ou bloqués.

Chaque bouton X / Y / Z (couleurs des axes du repère) est enfoncé quand la rotation autour de
cet axe du monde est permise ; un cadenas le remplace quand elle est bloquée. ⟲ redresse la
vue (horizon droit). Voir rendu/navigation.py pour le comportement de chaque combinaison.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QWidget

from ..i18n import tr
from .widgets import icone_cadenas

COULEURS = {"x": "#e0524f", "y": "#4fb05a", "z": "#4f86e0"}
MARGE = 8


class CommandesRotation(QWidget):
    """Coin supérieur gauche de la vue : boutons X, Y, Z (axe libre / bloqué) et ⟲."""
    libresChanges = Signal(tuple)       # (x, y, z) : True = rotation permise
    redresserDemande = Signal()

    def __init__(self, vue, libres=(True, True, False)):
        super().__init__(vue)
        self.setObjectName("commandes_rotation")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(
            "QWidget#commandes_rotation { background: rgba(20, 22, 26, 170); border-radius: 6px; }"
            "QLabel { color: #d8dce2; background: transparent; padding: 0 2px; }"
            "QToolButton { color: #d8dce2; background: rgba(255,255,255,18); border: 1px solid #555a62;"
            " border-radius: 4px; min-width: 24px; min-height: 22px; font-weight: bold; }"
            "QToolButton:hover { border-color: #9aa4b2; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        lab = QLabel(tr("Rotation"))
        lab.setToolTip(self._aide())
        lay.addWidget(lab)
        self.boutons = {}
        for i, a in enumerate("xyz"):
            b = QToolButton()
            b.setCheckable(True)
            b.setChecked(bool(libres[i]))
            b.toggled.connect(self._changer)
            lay.addWidget(b)
            self.boutons[a] = b
        self.redresser = QToolButton()
        self.redresser.setText("⟲")
        self.redresser.setToolTip(tr("Redresser la vue : verticale du modèle en haut de l'écran"))
        self.redresser.clicked.connect(self.redresserDemande)
        lay.addWidget(self.redresser)
        self._maj()
        vue.installEventFilter(self)
        self.adjustSize()
        self.move(MARGE, MARGE)
        self.show()
        self.raise_()

    @staticmethod
    def _aide():
        return tr("Axes autour desquels le glisser-gauche fait tourner la vue (axes du monde).\n"
                  "X et Y : platine, l'horizon reste droit et le modèle ne passe jamais à l'envers.\n"
                  "X, Y et Z : rotation libre.\n"
                  "Un seul axe : rotation dans le plan perpendiculaire (Z seul : plan Oxy).\n"
                  "Maj + glisser : déplacer ; molette : zoomer.")

    def libres(self) -> tuple:
        return tuple(self.boutons[a].isChecked() for a in "xyz")

    def definir(self, libres):
        for a, v in zip("xyz", libres):
            b = self.boutons[a]
            b.blockSignals(True)
            b.setChecked(bool(v))
            b.blockSignals(False)
        self._maj()

    def _changer(self, _=None):
        self._maj()
        self.libresChanges.emit(self.libres())

    def _maj(self):
        for a, b in self.boutons.items():
            c = COULEURS[a]
            if b.isChecked():
                b.setIcon(icone_cadenas(False, "#00000000"))
                b.setText(a.upper())
                b.setStyleSheet(f"QToolButton {{ background: {c}; border-color: {c}; color: white; }}")
                b.setToolTip(tr("Rotation autour de {axe} permise (cliquer pour la bloquer)", axe=a.upper()))
            else:
                b.setIcon(icone_cadenas(True, c))
                b.setText(a.upper())
                b.setStyleSheet(f"QToolButton {{ color: {c}; }}")
                b.setToolTip(tr("Rotation autour de {axe} bloquée (cliquer pour la permettre)", axe=a.upper()))
            b.setToolButtonStyle(Qt.ToolButtonTextOnly if b.isChecked() else Qt.ToolButtonTextBesideIcon)
        self.adjustSize()

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Resize:
            self.move(MARGE, MARGE)
            self.raise_()
        return False
