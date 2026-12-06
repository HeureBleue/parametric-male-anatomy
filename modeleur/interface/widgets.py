"""Petits composants d'interface réutilisables."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QSlider, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..i18n import tr


class Curseur(QWidget):
    """Curseur + champ numérique + bouton de remise à la valeur par défaut.

    Émet `valeurChangee(valeur)` (float ou int) et `glissement(bool)` au début et à la
    fin d'un glissement de la souris (l'application s'en sert pour un aperçu allégé).
    """
    valeurChangee = Signal(object)
    glissement = Signal(bool)

    def __init__(self, meta: dict, parent=None):
        super().__init__(parent)
        self.meta = meta
        self.entier = meta["type"] == "int"
        self.mini, self.maxi, self.pas = meta["mini"], meta["maxi"], meta.get("pas", 0.01)
        self.n = max(1, min(4000, int(round((self.maxi - self.mini) / self.pas))))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.n)
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if self.entier:
            self.champ = QSpinBox()
            self.champ.setRange(int(self.mini), int(self.maxi))
            self.champ.setSingleStep(int(self.pas))
        else:
            self.champ = QDoubleSpinBox()
            dec = 0 if self.pas >= 1 else (1 if self.pas >= 0.1 else (2 if self.pas >= 0.01 else 3))
            self.champ.setDecimals(dec)
            self.champ.setRange(self.mini, self.maxi)
            self.champ.setSingleStep(self.pas)
        self.champ.setKeyboardTracking(False)
        self.champ.setFixedWidth(74)
        if meta.get("unite"):
            self.champ.setSuffix(" " + meta["unite"])
        self.raz = QToolButton()
        self.raz.setText("↺")
        self.defaut = meta["defaut"]
        self.raz.setToolTip(tr("Valeur par défaut : {v}", v=meta["defaut"]))
        self.raz.setAutoRaise(True)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.champ)
        lay.addWidget(self.raz)

        self.slider.valueChanged.connect(self._depuis_slider)
        self.champ.valueChanged.connect(self._depuis_champ)
        self.slider.sliderPressed.connect(lambda: self.glissement.emit(True))
        self.slider.sliderReleased.connect(lambda: self.glissement.emit(False))
        self.raz.clicked.connect(lambda: self._emettre(self.defaut, maj=True))
        self.definir(meta["defaut"])

    def _vers_pos(self, v):
        return int(round((v - self.mini) / (self.maxi - self.mini) * self.n))

    def _depuis_slider(self, pos):
        v = self.mini + (self.maxi - self.mini) * pos / self.n
        if self.entier:
            v = int(round(v))
        else:
            v = round(round(v / self.pas) * self.pas, 6)
        self.champ.blockSignals(True)
        self.champ.setValue(v)
        self.champ.blockSignals(False)
        self.valeurChangee.emit(v)

    def _depuis_champ(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(self._vers_pos(v))
        self.slider.blockSignals(False)
        self.valeurChangee.emit(int(v) if self.entier else float(v))

    def _emettre(self, v, maj=False):
        if maj:
            self.definir(v)
        self.valeurChangee.emit(v)

    def definir(self, v):
        """Affiche une valeur sans émettre de signal."""
        for w in (self.slider, self.champ):
            w.blockSignals(True)
        self.champ.setValue(v)
        self.slider.setValue(self._vers_pos(v))
        for w in (self.slider, self.champ):
            w.blockSignals(False)

    def valeur(self):
        return self.champ.value()

    def definir_defaut(self, v=None):
        """Valeur rendue par ↺ : celle du modèle (v) ou, sans v, la valeur d'origine."""
        origine = self.meta["defaut"]
        self.defaut = origine if v is None else v
        if v is None or v == origine:
            self.raz.setToolTip(tr("Valeur par défaut : {v}", v=origine))
        else:
            self.raz.setToolTip(tr("Défaut de ce modèle : {v} (origine : {o})", v=v, o=origine))


class Case(QCheckBox):
    """Case à cocher avec la même interface que `Curseur`."""
    valeurChangee = Signal(object)

    def __init__(self, texte, valeur=False, parent=None):
        super().__init__(texte, parent)
        self.setChecked(valeur)
        self.toggled.connect(lambda b: self.valeurChangee.emit(bool(b)))

    def definir(self, v):
        self.blockSignals(True)
        self.setChecked(bool(v))
        self.blockSignals(False)


class BoutonCouleur(QPushButton):
    """Bouton affichant une couleur ; un clic ouvre le sélecteur. Émet la couleur « #rrggbb »."""
    couleurChangee = Signal(str)

    def __init__(self, couleur="#ffffff", parent=None):
        super().__init__(parent)
        self.setFixedHeight(22)
        self.definir(couleur)
        self.clicked.connect(self._choisir)

    def definir(self, couleur):
        self._couleur = couleur
        self.setStyleSheet(f"background-color: {couleur}; border: 1px solid #666; border-radius: 3px;")
        self.setToolTip(couleur)

    def _choisir(self):
        c = QColorDialog.getColor(QColor(self._couleur), self, tr("Choisir une couleur"))
        if c.isValid():
            self.definir(c.name())
            self.couleurChangee.emit(c.name())


class Section(QWidget):
    """Section repliable : un en-tête cliquable et un contenu."""

    def __init__(self, titre, ouverte=False, parent=None, bouton=None):
        super().__init__(parent)
        self.setObjectName("section")                    # carte arrondie : apparence.feuille_de_style
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        self.entete = QToolButton()
        self.entete.setText(titre)
        self.entete.setCheckable(True)
        self.entete.setChecked(ouverte)
        self.entete.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.entete.setArrowType(Qt.DownArrow if ouverte else Qt.RightArrow)
        self.entete.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.entete.setObjectName("entete_section")     # style : apparence.feuille_de_style
        self.contenu = QWidget()
        self.contenu.setVisible(ouverte)
        boutons = [] if bouton is None else (list(bouton) if isinstance(bouton, (list, tuple)) else [bouton])
        if not boutons:
            lay.addWidget(self.entete)
        else:                              # boutons d'action à droite de l'en-tête (verrou, réinitialiser…)
            ligne = QWidget()
            ligne.setObjectName("ligne_section")
            lh = QHBoxLayout(ligne)
            lh.setContentsMargins(0, 0, 4, 0)
            lh.setSpacing(0)
            lh.addWidget(self.entete, 1)
            for b in boutons:
                b.setAutoRaise(True)
                lh.addWidget(b)
            lay.addWidget(ligne)
        self.bouton = boutons[-1] if boutons else None
        self.boutons = boutons
        lay.addWidget(self.contenu)
        self.entete.toggled.connect(self._basculer)

    def _basculer(self, ouverte):
        self.entete.setArrowType(Qt.DownArrow if ouverte else Qt.RightArrow)
        self.contenu.setVisible(ouverte)


def etiquette(texte, aide=""):
    lab = QLabel(texte)
    lab.setToolTip(aide)
    lab.setWordWrap(False)
    return lab


# ---------------------------------------------------------------------------- icônes dessinées
def _icone(dessin, couleur, taille=16) -> QIcon:
    """Icône vectorielle (dessinée à 4× puis réduite) : nette à toutes les échelles d'écran."""
    pm = QPixmap(taille * 4, taille * 4)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(4, 4)
    dessin(p, QColor(couleur))
    p.end()
    return QIcon(pm)


def icone_cadenas(ferme: bool, couleur="#9aa4b2") -> QIcon:
    def dessin(p, c):
        p.setPen(QPen(c, 1.7, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        anse = QPainterPath()
        if ferme:
            anse.moveTo(5, 7.5)
            anse.lineTo(5, 5.5)
            anse.arcTo(QRectF(5, 2, 6, 7), 180, -180)
            anse.lineTo(11, 7.5)
        else:                                   # anse ouverte, relevée à droite
            anse.moveTo(5, 7.5)
            anse.lineTo(5, 4.5)
            anse.arcTo(QRectF(5, 1, 6, 7), 180, -180)
        p.drawPath(anse)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(3, 7.5, 10, 7), 1.5, 1.5)
        p.setBrush(QColor(0, 0, 0, 110))
        p.drawEllipse(QPointF(8, 10.6), 1.1, 1.1)
        p.drawRect(QRectF(7.55, 10.6, 0.9, 2.2))
    return _icone(dessin, couleur)


def icone_epingle(couleur="#9aa4b2") -> QIcon:
    """Épingle : « fixer ces valeurs comme défaut du modèle »."""
    def dessin(p, c):
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        tete = QPainterPath()
        tete.moveTo(5, 1.5)
        tete.lineTo(11, 1.5)
        tete.lineTo(10, 3)
        tete.lineTo(10, 7)
        tete.lineTo(12.5, 9.5)
        tete.lineTo(3.5, 9.5)
        tete.lineTo(6, 7)
        tete.lineTo(6, 3)
        tete.closeSubpath()
        p.drawPath(tete)
        p.setPen(QPen(c, 1.5, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(8, 9.5), QPointF(8, 15))
    return _icone(dessin, couleur)


def demander_nom(parent, titre, invite, texte, dossier_favoris):
    """Boîte « nom » avec un bouton 🎲 qui tire un autre prénom dans donnees/prenoms.txt.
    Renvoie (nom, ok) comme QInputDialog.getText."""
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLineEdit, QToolButton, QVBoxLayout
    from ..fichiers import favoris as FV
    dlg = QDialog(parent)
    dlg.setWindowTitle(titre)
    lay = QVBoxLayout(dlg)
    lay.addWidget(QLabel(invite))
    ligne = QHBoxLayout()
    champ = QLineEdit(texte)
    champ.selectAll()
    de = QToolButton()
    de.setObjectName("prenom_au_hasard")
    de.setText("🎲")
    de.setToolTip(tr("Autre prénom au hasard (liste : donnees/prenoms.txt)"))
    de.clicked.connect(lambda: champ.setText(FV.nom_aleatoire(dossier_favoris, sauf=champ.text().strip())))
    ligne.addWidget(champ, 1)
    ligne.addWidget(de)
    lay.addLayout(ligne)
    boutons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    boutons.accepted.connect(dlg.accept)
    boutons.rejected.connect(dlg.reject)
    lay.addWidget(boutons)
    dlg.champ, dlg.de = champ, de
    if getattr(parent, "_dialogue_nom_test", None):   # tests : inspecter la boîte sans l'afficher
        return parent._dialogue_nom_test(dlg)
    ok = dlg.exec() == QDialog.Accepted
    return champ.text(), ok
