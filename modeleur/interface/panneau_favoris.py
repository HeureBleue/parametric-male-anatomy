"""Onglet Favoris : galerie des modèles enregistrés (vignette, nom, longueur à la règle).

Le panneau ne connaît pas le modèle : il émet des demandes (ajouter, charger, mettre à jour)
que la fenêtre traite, et gère lui-même renommer / supprimer / filtrer.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMenu, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from ..fichiers import favoris as FV
from ..i18n import tr

COURT = {"Longueur à la règle (pubis → pointe)": "Longueur à la règle",
         "Longueur os pressé (règle enfoncée jusqu'à l'os)": "Os pressé",
         "Circonférence plan intermédiaire": "Circonférence (milieu)",
         "Volume de la tige et du gland": "Volume"}


class PanneauFavoris(QWidget):
    ajoutDemande = Signal()
    chargementDemande = Signal(object)        # Favori
    miseAJourDemandee = Signal(object)        # Favori

    def __init__(self, dossier, parent=None):
        super().__init__(parent)
        self.dossier = Path(dossier)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        self.b_ajouter = QPushButton("★  " + tr("Ajouter le modèle actuel aux favoris"))
        self.b_ajouter.setToolTip(tr("Enregistre les paramètres, la couleur de peau et une vignette de la vue (Ctrl+D)"))
        self.b_ajouter.clicked.connect(self.ajoutDemande.emit)
        lay.addWidget(self.b_ajouter)

        self.filtre = QLineEdit()
        self.filtre.setPlaceholderText(tr("Rechercher un favori…"))
        self.filtre.setClearButtonEnabled(True)
        self.filtre.textChanged.connect(self._filtrer)
        lay.addWidget(self.filtre)

        self.liste = QListWidget()
        self.liste.setViewMode(QListView.IconMode)
        self.liste.setIconSize(QSize(128, 128))
        self.liste.setGridSize(QSize(150, 182))
        self.liste.setResizeMode(QListView.Adjust)
        self.liste.setMovement(QListView.Static)
        self.liste.setWordWrap(True)
        self.liste.setUniformItemSizes(True)
        self.liste.setSelectionMode(QListWidget.SingleSelection)
        self.liste.setContextMenuPolicy(Qt.CustomContextMenu)
        self.liste.customContextMenuRequested.connect(self._menu)
        self.liste.itemDoubleClicked.connect(lambda it: self.chargementDemande.emit(it.data(Qt.UserRole)))
        self.liste.itemSelectionChanged.connect(self._etat_boutons)
        lay.addWidget(self.liste, 1)

        self.case_peau = QCheckBox(tr("Reprendre aussi la couleur de peau"))
        self.case_peau.setChecked(True)
        self.case_peau.setToolTip(tr("Au chargement, applique aussi le matériau enregistré (couleurs, rendu de peau)"))
        lay.addWidget(self.case_peau)

        rang = QHBoxLayout()
        self.b_charger = QPushButton(tr("Charger"))
        self.b_charger.clicked.connect(lambda: self._sur_selection(self.chargementDemande.emit))
        self.b_renommer = QPushButton(tr("Renommer"))
        self.b_renommer.clicked.connect(lambda: self._sur_selection(self.renommer_dialogue))
        self.b_maj = QPushButton(tr("Mettre à jour"))
        self.b_maj.setToolTip(tr("Remplace ce favori par le modèle actuel (même nom)"))
        self.b_maj.clicked.connect(lambda: self._sur_selection(self._confirmer_mise_a_jour))
        self.b_supprimer = QPushButton(tr("Supprimer"))
        self.b_supprimer.clicked.connect(lambda: self._sur_selection(self.supprimer_dialogue))
        for b in (self.b_charger, self.b_renommer, self.b_maj, self.b_supprimer):
            rang.addWidget(b)
        lay.addLayout(rang)

        bas = QHBoxLayout()
        self.lab_info = QLabel()
        self.lab_info.setObjectName("aide")
        bas.addWidget(self.lab_info, 1)
        b = QPushButton(tr("Ouvrir le dossier"))
        b.clicked.connect(self.ouvrir_dossier)
        bas.addWidget(b)
        lay.addLayout(bas)
        # le dossier est surveillé : un favori ajouté ou effacé ailleurs apparaît tout seul
        self.dossier.mkdir(parents=True, exist_ok=True)
        self._veille = QFileSystemWatcher([str(self.dossier)], self)
        self._delai = QTimer(self, singleShot=True, interval=300)
        self._delai.timeout.connect(self.actualiser)
        self._veille.directoryChanged.connect(lambda _: self._delai.start())
        self.actualiser()

    # ------------------------------------------------------------------ liste
    def favoris(self) -> list:
        return [self.liste.item(i).data(Qt.UserRole) for i in range(self.liste.count())]

    def actualiser(self, selection: Path | None = None):
        courant = self.selection()
        cible = selection or (courant.chemin if courant else None)
        self.liste.clear()
        favs = FV.lister(self.dossier)
        for fav in favs:
            mes = fav.mesures
            ligne = fav.nom
            regle = mes.get("Longueur à la règle (pubis → pointe)")
            if regle is not None:
                ligne += f"\n{regle:.1f} cm"
            it = QListWidgetItem(ligne)
            it.setData(Qt.UserRole, fav)
            it.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            if fav.vignette.exists():
                it.setIcon(QIcon(QPixmap(str(fav.vignette))))
            infos = [f"<b>{fav.nom}</b>", fav.date.replace("T", " ")]
            unites = {"Volume": " cm³"}
            infos += [f"{tr(COURT.get(k, k))} : {v:.1f}{unites.get(COURT.get(k, k), ' cm')}" for k, v in mes.items()]
            it.setToolTip("<br>".join(infos))
            self.liste.addItem(it)
            if cible is not None and fav.chemin == cible:
                it.setSelected(True)
                self.liste.setCurrentItem(it)
        n = len(favs)
        self.lab_info.setText(tr("{n} favoris · double-clic pour charger" if n > 1 else "{n} favori · double-clic pour charger",
                                 n=n))
        self._filtrer(self.filtre.text())
        self._etat_boutons()

    def selection(self):
        items = self.liste.selectedItems()
        return items[0].data(Qt.UserRole) if items else None

    def _sur_selection(self, action):
        fav = self.selection()
        if fav is not None:
            action(fav)

    def _etat_boutons(self):
        actif = self.selection() is not None
        for b in (self.b_charger, self.b_renommer, self.b_maj, self.b_supprimer):
            b.setEnabled(actif)

    def _filtrer(self, texte):
        t = texte.strip().lower()
        for i in range(self.liste.count()):
            it = self.liste.item(i)
            it.setHidden(bool(t) and t not in it.data(Qt.UserRole).nom.lower())

    def _menu(self, pos):
        it = self.liste.itemAt(pos)
        if it is None:
            return
        fav = it.data(Qt.UserRole)
        m = QMenu(self)
        m.addAction(tr("Charger"), lambda: self.chargementDemande.emit(fav))
        m.addAction(tr("Renommer…"), lambda: self.renommer_dialogue(fav))
        m.addAction(tr("Mettre à jour avec le modèle actuel"), lambda: self._confirmer_mise_a_jour(fav))
        m.addSeparator()
        m.addAction(tr("Supprimer…"), lambda: self.supprimer_dialogue(fav))
        m.exec(self.liste.mapToGlobal(pos))

    # ------------------------------------------------------------------ actions
    def renommer(self, fav, nom):
        nom = nom.strip()
        if nom and nom != fav.nom:
            fav = FV.renommer(fav, nom)
            self.actualiser(fav.chemin)
        return fav

    def renommer_dialogue(self, fav):
        from .widgets import demander_nom
        nom, ok = demander_nom(self, tr("Renommer le favori"), tr("Nom :"), fav.nom, self.dossier)
        if ok:
            self.renommer(fav, nom)

    def supprimer(self, fav):
        FV.supprimer(fav)
        self.actualiser()

    def supprimer_dialogue(self, fav):
        r = QMessageBox.question(self, tr("Supprimer le favori"),
                                 tr("Supprimer « {nom} » ?\n\nSes fichiers seront effacés du dossier des "
                                    "favoris ; on ne peut pas l'annuler.", nom=fav.nom),
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.supprimer(fav)

    def _confirmer_mise_a_jour(self, fav):
        r = QMessageBox.question(self, tr("Mettre à jour le favori"),
                                 tr("Remplacer « {nom} » par le modèle actuel ?", nom=fav.nom),
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.miseAJourDemandee.emit(fav)

    def ouvrir_dossier(self):
        self.dossier.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.dossier)))
