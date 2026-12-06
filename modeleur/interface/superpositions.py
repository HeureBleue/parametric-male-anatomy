"""Petits panneaux posés sur la vue 3D, le long du bord droit : « Vue » et « Afficher ».

Même allure que le panneau Rotation du coin supérieur gauche (commandes_rotation.py) : fond
sombre arrondi, titre, boutons empilés. Chaque bouton reprend une action de la fenêtre
(texte, infobulle, état coché) : menu Vue, raccourcis et boutons restent d'accord.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from ..i18n import tr

MARGE = 8
BLEU = "#4f86e0"
STYLE = (
    "QWidget#superposition { background: #24272c; border-radius: 6px; }"
    "QLabel { color: #d8dce2; background: transparent; padding: 0 2px; font-weight: bold; }"
    "QToolButton { color: #d8dce2; background: #33363b; border: 1px solid #555a62;"
    " border-radius: 4px; min-height: 22px; padding: 0 6px; }"
    "QToolButton:hover { border-color: #9aa4b2; }"
    f"QToolButton:checked {{ background: {BLEU}; border-color: {BLEU}; color: white; }}"
    "QToolButton#etoile { color: #f0c24b; font-weight: bold; }"
    "QToolButton::menu-indicator { image: none; width: 0; }")     # « ▾ » est déjà dans le texte


class PanneauSuperpose(QWidget):
    """Un titre et une pile de boutons, sur fond sombre arrondi."""

    def __init__(self, titre, parent=None):
        super().__init__(parent)
        self.setObjectName("superposition")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(6, 4 if titre else 6, 6, 6)
        self._lay.setSpacing(3)
        self.titre = QLabel(tr(titre) if titre else "")
        self.titre.setVisible(bool(titre))
        self._lay.addWidget(self.titre)
        self.boutons: list[QToolButton] = []

    def ajouter_action(self, action):
        """Bouton relié à une action (texte, infobulle, case cochée)."""
        b = QToolButton()
        b.setDefaultAction(action)
        return self._ajouter(b)

    def ajouter_menu(self, texte, menu, aide=""):
        """Bouton qui ouvre un menu (« Plus ▾ », « Objet ▾ »)."""
        b = QToolButton()
        b.setText(texte)
        b.setToolTip(aide)
        b.setMenu(menu)
        b.setPopupMode(QToolButton.InstantPopup)
        return self._ajouter(b)

    def _ajouter(self, b):
        b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b.setToolButtonStyle(Qt.ToolButtonTextOnly)
        b.setCursor(Qt.PointingHandCursor)
        self._lay.addWidget(b)
        self.boutons.append(b)
        return b


class ColonneSuperposee(QWidget):
    """Colonne transparente collée au bord droit de la vue, qui empile les panneaux."""

    def __init__(self, vue):
        super().__init__(vue)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(MARGE)
        self.panneaux: list[PanneauSuperpose] = []
        self._vue = vue
        vue.installEventFilter(self)
        self.show()

    def ajouter(self, titre) -> PanneauSuperpose:
        p = PanneauSuperpose(titre, self)
        self._lay.addWidget(p)
        self.panneaux.append(p)
        self.placer()
        return p

    def placer(self):
        self.adjustSize()
        self.move(max(MARGE, self._vue.width() - self.width() - MARGE), MARGE)
        self.raise_()

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.Resize, QEvent.Show):
            self.placer()
        return False
