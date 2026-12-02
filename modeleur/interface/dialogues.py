"""Boîtes de dialogue d'exportation."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLineEdit, QPushButton, QSpinBox, QVBoxLayout)

from ..fichiers.images import VUES_STANDARD
from ..i18n import tr

NOMS_VUES = {"courante": "Vue actuelle", "face": "Face", "trois_quarts": "Trois-quarts",
             "profil_droit": "Profil droit", "profil_gauche": "Profil gauche", "dessus": "Dessus",
             "dessous": "Dessous", "trois_quarts_gauche": "Trois-quarts gauche",
             "contre_plongee": "Contre-plongée", "plongee": "Plongée",
             "arriere_trois_quarts": "Trois-quarts arrière"}


class DialogueMaillage(QDialog):
    """Choix du format, de l'unité, des pièces et du fichier pour l'export OBJ / STL."""

    def __init__(self, pieces, dossier, nom_base, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Exporter le maillage"))
        lay = QFormLayout(self)
        self.format = QComboBox()
        self.format.addItems([tr("OBJ (quadrangles, normales, UV)"), tr("STL binaire (triangles)")])
        lay.addRow(tr("Format"), self.format)
        self.unite = QComboBox()
        self.unite.addItems([tr("Centimètres"), tr("Millimètres (impression 3D)")])
        lay.addRow(tr("Unité"), self.unite)
        self.cases = {}
        for nom in pieces:
            c = QCheckBox(tr({"verge": "Verge et socle", "scrotum": "Scrotum"}.get(nom, nom)))
            c.setChecked(True)
            self.cases[nom] = c
            lay.addRow(c)
        ligne = QHBoxLayout()
        self.chemin = QLineEdit(str(Path(dossier) / f"{nom_base}.obj"))
        parcourir = QPushButton("…")
        parcourir.clicked.connect(self._parcourir)
        ligne.addWidget(self.chemin, 1)
        ligne.addWidget(parcourir)
        lay.addRow(tr("Fichier"), ligne)
        self.format.currentIndexChanged.connect(self._extension)
        boutons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        boutons.accepted.connect(self.accept)
        boutons.rejected.connect(self.reject)
        lay.addRow(boutons)
        self.resize(520, 0)

    def _ext(self):
        return ".obj" if self.format.currentIndex() == 0 else ".stl"

    def _extension(self):
        self.chemin.setText(str(Path(self.chemin.text()).with_suffix(self._ext())))
        if self.format.currentIndex() == 1:
            self.unite.setCurrentIndex(1)

    def _parcourir(self):
        filtre = "OBJ (*.obj)" if self._ext() == ".obj" else "STL (*.stl)"
        c, _ = QFileDialog.getSaveFileName(self, tr("Exporter"), self.chemin.text(), filtre)
        if c:
            self.chemin.setText(str(Path(c).with_suffix(self._ext())))

    def choix(self):
        return {
            "format": "obj" if self.format.currentIndex() == 0 else "stl",
            "echelle": 1.0 if self.unite.currentIndex() == 0 else 10.0,
            "pieces": [n for n, c in self.cases.items() if c.isChecked()],
            "chemin": self.chemin.text(),
        }


class DialogueImages(QDialog):
    """Export de vues PNG et de cartes de référence du modèle 3D."""

    def __init__(self, dossier, prefixe, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Exporter des images"))
        lay = QVBoxLayout(self)
        gv = QGroupBox(tr("Vues"))
        lv = QVBoxLayout(gv)
        self.vues = {}
        for nom in ["courante"] + list(VUES_STANDARD):
            c = QCheckBox(tr(NOMS_VUES[nom]))
            c.setChecked(nom == "courante")
            self.vues[nom] = c
            lv.addWidget(c)
        lay.addWidget(gv)

        gi = QGroupBox(tr("Images"))
        fi = QFormLayout(gi)
        self.largeur = QSpinBox()
        self.largeur.setRange(256, 8192)
        self.largeur.setSingleStep(256)
        self.largeur.setValue(1536)
        fi.addRow(tr("Largeur (px)"), self.largeur)
        self.hauteur = QSpinBox()
        self.hauteur.setRange(256, 8192)
        self.hauteur.setSingleStep(256)
        self.hauteur.setValue(1536)
        fi.addRow(tr("Hauteur (px)"), self.hauteur)
        self.rendu = QCheckBox(tr("Rendu (comme à l'écran)"))
        self.rendu.setChecked(True)
        fi.addRow(self.rendu)
        self.transparent = QCheckBox(tr("Fond transparent"))
        fi.addRow(self.transparent)
        self.profondeur = QCheckBox(tr("Carte de profondeur (8 et 16 bits)"))
        self.profondeur.setChecked(True)
        fi.addRow(self.profondeur)
        self.normales = QCheckBox(tr("Carte de normales (repère caméra)"))
        self.normales.setChecked(True)
        fi.addRow(self.normales)
        self.masque = QCheckBox(tr("Masque (silhouette)"))
        self.masque.setChecked(True)
        fi.addRow(self.masque)
        lay.addWidget(gi)

        f = QFormLayout()
        ligne = QHBoxLayout()
        self.dossier = QLineEdit(str(dossier))
        parcourir = QPushButton("…")
        parcourir.clicked.connect(self._parcourir)
        ligne.addWidget(self.dossier, 1)
        ligne.addWidget(parcourir)
        f.addRow(tr("Dossier"), ligne)
        self.prefixe = QLineEdit(prefixe)
        f.addRow(tr("Préfixe"), self.prefixe)
        lay.addLayout(f)
        boutons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        boutons.accepted.connect(self.accept)
        boutons.rejected.connect(self.reject)
        lay.addWidget(boutons)
        self.resize(460, 0)

    def _parcourir(self):
        d = QFileDialog.getExistingDirectory(self, tr("Dossier d'export"), self.dossier.text())
        if d:
            self.dossier.setText(d)

    def choix(self):
        return {
            "vues": [n for n, c in self.vues.items() if c.isChecked()],
            "taille": (self.largeur.value(), self.hauteur.value()),
            "rendu": self.rendu.isChecked(),
            "transparent": self.transparent.isChecked(),
            "profondeur": self.profondeur.isChecked(),
            "normales": self.normales.isChecked(),
            "masque": self.masque.isChecked(),
            "dossier": self.dossier.text(),
            "prefixe": self.prefixe.text().strip() or "modele",
        }
