"""Fenêtre principale : relie paramètres, moteur géométrique, scène et fichiers.

Flux d'une modification
-----------------------
curseur → `valeurModifiee` → commande d'annulation (QUndoStack) → `appliquer_reglage`
→ minuteur 0 ms (regroupe les événements en rafale) → `construire_modele` → `Scene.afficher`
(mise à jour en place) → barre d'état et mesures.

Pendant qu'on fait glisser un curseur, le modèle est reconstruit à résolution réduite
(aperçu fluide), puis en pleine résolution au relâchement.
"""
from __future__ import annotations

import json
import logging
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from PySide6.QtCore import QObject, QProcess, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QApplication, QDialog, QDockWidget, QFileDialog, QHeaderView, QLabel, QMainWindow,
                               QMenu, QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)
from pyvistaqt import QtInteractor

from .. import __version__
from ..fichiers import favoris as FV
from ..fichiers import images as fimages
from ..fichiers import maillages, parametres_json
from ..physique import suivi
from .organisation import INCLUS_DANS_COEUR, REQUIS_PAR_COEUR, SANS_EFFET_AVEC_COEUR
from ..geometrie import construire_modele
from ..geometrie.maillage import bilan_qualite
from ..i18n import langue, tr
from ..parametres import GROUPES, Parametres, definition, titre_groupe
from ..rendu.navigation import StyleRotation
from ..rendu.scene import Scene
from .commandes_rotation import CommandesRotation
from .dialogues import DialogueImages, DialogueMaillage
from .panneau_favoris import PanneauFavoris
from .panneau_parametres import PanneauParametres
from .widgets import demander_nom
from . import apparence
from .panneau_reglages import PanneauReglages
from .panneau_rendu import IMAGES, PanneauRendu
from .superpositions import ColonneSuperposee
from .schemas import PanneauSchemas

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_PREREGLAGES = RACINE / "prereglages"
journal = logging.getLogger("modeleur3d")


# =========================================================================== annulation
ANNULE = ("annulé", "")       # résultat d'un calcul arrêté par l'utilisateur


class CommandeReglage(QUndoCommand):
    """Changement d'un réglage ; les changements rapprochés d'un même réglage fusionnent."""

    def __init__(self, fenetre, groupe, cle, avant, apres):
        super().__init__(f"{definition(groupe, cle).get('libelle', cle)} = {apres}")
        self.f, self.groupe, self.cle, self.avant, self.apres = fenetre, groupe, cle, avant, apres
        self.instant = time.monotonic()

    def id(self):
        return 1

    def mergeWith(self, autre):
        if (autre.groupe, autre.cle) != (self.groupe, self.cle) or autre.instant - self.instant > 2.0:
            return False
        self.apres, self.instant = autre.apres, autre.instant
        self.setText(autre.text())
        return True

    def redo(self):
        self.f.appliquer_reglage(self.groupe, self.cle, self.apres)

    def undo(self):
        self.f.appliquer_reglage(self.groupe, self.cle, self.avant)


class CommandeJeu(QUndoCommand):
    """Remplacement de tous les paramètres (préréglage, fichier, réinitialisation)."""

    def __init__(self, fenetre, avant: Parametres, apres: Parametres, texte):
        super().__init__(texte)
        self.f, self.avant, self.apres = fenetre, avant.copie(), apres.copie()

    def redo(self):
        self.f.appliquer_jeu(self.apres)

    def undo(self):
        self.f.appliquer_jeu(self.avant)


# =========================================================================== fenêtre
# disposition des panneaux enregistrée : on l'oublie quand les panneaux changent (Favoris,
# Réglages et Rendu ne sont plus des panneaux depuis la version 2)
VERSION_DISPOSITION = 2
MAX_FAVORIS_MENU = 20


def _fenetre_outil(parent, contenu, titre, taille):
    """Fenêtre non modale qui garde son contenu (Favoris, Préférences)."""
    d = QDialog(parent)
    d.setWindowTitle(tr(titre))
    lay = QVBoxLayout(d)
    lay.setContentsMargins(4, 4, 4, 4)
    lay.addWidget(contenu)
    d.resize(*taille)
    return d


def _montrer(dialogue):
    dialogue.show()
    dialogue.raise_()
    dialogue.activateWindow()


class _Signaux(QObject):
    """Résultat du fil de travail, remis à la fenêtre dans le fil de l'interface."""
    fini = Signal()


class FenetrePrincipale(QMainWindow):
    def __init__(self, confirmer_fermeture=True, fichier_reglages=None):
        super().__init__()
        self.params = Parametres()
        self.defauts_modele: dict[tuple[str, str], object] = {}   # « défaut pour ce modèle » (épingle)
        self.modele = None
        self.chemin: Path | None = None
        self._nom: str | None = None       # nom du modèle (prénom tiré au hasard si nouveau)
        self.modifie = False
        self._glisse = False
        self._derniere_duree = 0.0
        self.reglages = QSettings(str(fichier_reglages or RACINE / "config.ini"), QSettings.IniFormat)
        # favoris à côté du fichier de réglages (dossier du programme ; dossier temporaire en test)
        self.dossier_favoris = Path(fichier_reglages or RACINE / "config.ini").parent / "favoris"
        self.dossier = self.reglages.value("dossier", str(Path.home()))
        self._demande_confirmation = confirmer_fermeture
        self.confirmer_fermeture = confirmer_fermeture and self._lire_bool("interface/confirmer_abandon", True)
        self.apercu_pendant_glissement = self._lire_bool("interface/apercu_glissement", True)

        self.vue3d = QtInteractor(self, multi_samples=8, auto_update=False)
        self.setCentralWidget(self.vue3d)
        self.scene = Scene(self.vue3d)
        self._installer_navigation()
        self.pile = QUndoStack(self)
        self.pile.cleanChanged.connect(lambda propre: self._marquer(not propre))

        self._construire_docks()
        for zone in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea):   # panneaux groupés : onglets en haut
            self.setTabPosition(zone, QTabWidget.North)
        self._construire_menus()
        self._construire_barre_etat()
        self.setAcceptDrops(True)

        self._minuteur = QTimer(self)
        self._minuteur.setSingleShot(True)
        self._minuteur.setInterval(0)
        self._minuteur.timeout.connect(self._reconstruire)
        # fil de travail de la géométrie
        self._occupe = False
        self._en_attente = None
        self._file: queue.Queue = queue.Queue()
        self._verrou = threading.Lock()
        self._resultat = None
        self._signaux = _Signaux()
        self._signaux.fini.connect(self._sur_construit)
        # cœur physique : calculé à la demande ; dernier modèle de chaque sorte pour « avant / après »
        self._calcul_physique = False
        self._sorte_affichee = "ancien"
        self._paire = {}                         # {"cle": réglages, "ancien": modèle, "physique": modèle}
        self._minuteur_suivi = QTimer(self)
        self._minuteur_suivi.setInterval(150)
        self._minuteur_suivi.timeout.connect(self._maj_suivi)
        self._fil = threading.Thread(target=self._travailler, name="geometrie", daemon=True)
        self._fil.start()
        self._minuteur_mesures = QTimer(self)
        self._minuteur_mesures.setSingleShot(True)
        self._minuteur_mesures.setInterval(150)
        self._minuteur_mesures.timeout.connect(self._maj_mesures)

        self.resize(1500, 950)
        self._etat_initial = self.saveState(VERSION_DISPOSITION)          # pour « Rétablir la disposition des panneaux »
        geo = self.reglages.value("geometrie")
        if geo is not None:
            self.restoreGeometry(geo)
        etat = self.reglages.value("etat_fenetre")
        if etat is not None:
            self.restoreState(etat, VERSION_DISPOSITION)    # ancienne disposition : ignorée
        self._titre()
        self._reconstruire(recentrer=True)

    # ------------------------------------------------------------------ construction de l'interface
    def _installer_navigation(self):
        """Rotation au glisser-gauche avec axes verrouillables (coin supérieur gauche de la vue)."""
        brut = str(self.reglages.value("interface/rotation_libres", "110"))
        libres = tuple(c == "1" for c in (brut + "110")[:3]) if set(brut) <= {"0", "1"} else (True, True, False)
        self.navigation = StyleRotation(self.vue3d, debut=self.scene.alleger_rendu, fin=self.scene.retablir_rendu)
        self.navigation.libres = list(libres)
        self.navigation.installer()
        self.commandes_rotation = CommandesRotation(self.vue3d, libres)
        self.commandes_rotation.libresChanges.connect(self._sur_axes_rotation)
        self.commandes_rotation.redresserDemande.connect(self.scene.redresser)

    def _sur_axes_rotation(self, libres):
        self.navigation.libres = list(libres)
        self.reglages.setValue("interface/rotation_libres", "".join("1" if v else "0" for v in libres))
        if libres == (True, True, False):         # retour à la platine : horizon remis droit
            self.scene.redresser()

    def _construire_docks(self):
        self.panneau = PanneauParametres()
        self.panneau.valeurModifiee.connect(self._sur_valeur)
        self.panneau.glissement.connect(self._sur_glissement)
        self.panneau.reglagesReinitialises.connect(self.reinitialiser_cles)
        self.panneau.reglagesOrigine.connect(lambda c, t: self.reinitialiser_cles(c, t, origine=True))
        self.panneau.defautModeleDemande.connect(self.definir_defaut_modele)
        self.panneau.defautModeleOublie.connect(self.oublier_defaut_modele)
        self.panneau.verrouChange.connect(lambda *_: self._marquer(True))
        self.panneau.calculDemande.connect(self.calculer_physique)
        self.panneau.comparaisonDemandee.connect(self.basculer_avant_apres)
        d = QDockWidget(tr("Paramètres du modèle"), self)
        d.setObjectName("dock_parametres")
        d.setWidget(self.panneau)
        d.setMinimumWidth(380)
        self.addDockWidget(Qt.LeftDockWidgetArea, d)
        self.dock_parametres = d

        # Favoris et Préférences : fenêtres ouvertes depuis la barre de menus
        self.panneau_favoris = PanneauFavoris(self.dossier_favoris)
        self.panneau_favoris.ajoutDemande.connect(self.ajouter_favori)
        self.panneau_favoris.chargementDemande.connect(self.charger_favori)
        self.panneau_favoris.miseAJourDemandee.connect(self.mettre_a_jour_favori)
        self.dialogue_favoris = _fenetre_outil(self, self.panneau_favoris, "Favoris", (420, 560))

        self.panneau_reglages = PanneauReglages(self.reglages)
        r = self.panneau_reglages
        r.apparenceChangee.connect(self._sur_apparence)
        r.apercuChange.connect(self.definir_apercu_glissement)
        r.confirmationChangee.connect(
            lambda b: setattr(self, "confirmer_fermeture", self._demande_confirmation and b))
        r.dispositionDemandee.connect(self.retablir_disposition)
        r.redemarrageDemande.connect(self.redemarrer)
        self.dialogue_preferences = _fenetre_outil(self, r, "Préférences", (460, 620))

        # Apparence (rendu) : troisième famille de la colonne de gauche ; couleurs de peau
        # rangées avec la peau
        self.panneau_rendu = PanneauRendu(self.scene)
        self.panneau_rendu.reglageScene.connect(lambda: (self._marquer(True), self._synchroniser_barre()))
        self.panneau.ajouter_onglet("Peau & physique", self.panneau_rendu.panneau_couleurs, "Couleurs de peau",
                                    "Couleurs de la peau et zones qui les utilisent")
        self.panneau.ajouter_famille(self.panneau_rendu, "Apparence",
                                     "Affichage, matériau, éclairage, image de référence, caméra et comparaison")
        self.panneau.pageChangee.connect(self._sur_page)

        self.panneau_schemas = PanneauSchemas()
        self.panneau_schemas.reglageChoisi.connect(self._aller_au_reglage)
        self.panneau.reglageSurvole.connect(self.panneau_schemas.montrer)
        self.panneau_schemas.suivre.setChecked(r.suivre.isChecked())
        self.panneau_schemas.suivre.toggled.connect(r.suivre.setChecked)
        r.suivreChange.connect(self.panneau_schemas.suivre.setChecked)
        d = QDockWidget(tr("Schémas"), self)
        d.setObjectName("dock_schemas")
        d.setWidget(self.panneau_schemas)
        d.setMinimumWidth(360)
        self.addDockWidget(Qt.RightDockWidgetArea, d)
        self.dock_schemas = d

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([tr("Mesure"), tr("Valeur")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.table)
        bouton = QPushButton(tr("Analyser la qualité du maillage"))
        bouton.clicked.connect(self.analyser_qualite)
        lay.addWidget(bouton)
        d = QDockWidget(tr("Mesures"), self)
        d.setObjectName("dock_mesures")
        d.setWidget(w)
        self.addDockWidget(Qt.RightDockWidgetArea, d)
        self.tabifyDockWidget(self.dock_schemas, d)
        self.dock_mesures = d
        self.dock_schemas.raise_()
        self._qualite = {}

    def _action(self, menu, texte, rappel, raccourci=None, aide=""):
        a = QAction(tr(texte), self)
        if raccourci:
            a.setShortcut(QKeySequence(raccourci))
        a.setStatusTip(tr(aide) if aide else "")
        a.triggered.connect(rappel)
        menu.addAction(a)
        return a

    def _construire_menus(self):
        mb = self.menuBar()
        m = mb.addMenu(tr("&Fichier"))
        self._action(m, "Nouveau (valeurs par défaut)", self.nouveau, QKeySequence.New)
        self._action(m, "Ouvrir des paramètres…", self.ouvrir_dialogue, QKeySequence.Open)
        self.menu_prereglages = m.addMenu(tr("Préréglages"))
        self._remplir_prereglages()
        self._action(m, "Autre prénom au hasard", self.changer_prenom, "Ctrl+R",
                     "Donne au modèle un autre prénom, tiré dans donnees/prenoms.txt")
        m.addSeparator()
        self._action(m, "Enregistrer", self.enregistrer, QKeySequence.Save)
        self._action(m, "Enregistrer sous…", self.enregistrer_sous, QKeySequence.SaveAs)
        m.addSeparator()
        self._action(m, "Importer une image de référence…", self.panneau_rendu.importer_image, "Ctrl+I")
        self._action(m, "Exporter le maillage (OBJ / STL)…", self.exporter_maillage, "Ctrl+E")
        self._action(m, "Exporter des images (PNG, profondeur, normales)…", self.exporter_images,
                     "Ctrl+Shift+E")
        self._action(m, "Capture rapide de la vue (PNG)…", self.capture_rapide, "Ctrl+P")
        m.addSeparator()
        self._action(m, "Quitter", self.close, QKeySequence.Quit)

        m = mb.addMenu(tr("&Édition"))
        a = self.pile.createUndoAction(self, tr("Annuler"))
        a.setShortcut(QKeySequence.Undo)
        m.addAction(a)
        a = self.pile.createRedoAction(self, tr("Rétablir"))
        a.setShortcut(QKeySequence("Ctrl+Y"))
        m.addAction(a)
        m.addSeparator()
        act = QAction(tr("Aperçu allégé pendant le glissement"), self, checkable=True)
        act.setChecked(self.apercu_pendant_glissement)
        act.toggled.connect(self.definir_apercu_glissement)
        m.addAction(act)
        self.act_apercu = act
        m.addSeparator()
        self._action(m, "Calculer la physique", self.calculer_physique, "F5")
        self._action(m, "Avant / après la physique", self.basculer_avant_apres, "F6")

        self._action(m, "Préférences…", self.montrer_preferences, "Ctrl+,",
                     "Thème, taille du texte, langue et autres préférences du programme")

        m = mb.addMenu(tr("&Vue"))
        colonne = ColonneSuperposee(self.vue3d)
        p_fav = colonne.ajouter("")
        self.act_etoile = QAction("★ " + tr("Favori"), self)
        self.act_etoile.setToolTip(tr("Ajouter le modèle aux favoris (son nom est demandé s'il n'a pas "
                                      "encore été choisi)"))
        self.act_etoile.triggered.connect(lambda _=False: self.ajouter_favori_rapide())
        self.bouton_etoile = p_fav.ajouter_action(self.act_etoile)
        self.bouton_etoile.setObjectName("etoile")
        p_vue = colonne.ajouter("Vue")
        plus = QMenu(tr("Autres vues"), self)
        for texte, court, nom, touche in [("Face", "Face", "face", "1"),
                                          ("Trois-quarts", "3/4", "trois_quarts", "2"),
                                          ("Trois-quarts gauche", None, "trois_quarts_gauche", "Shift+2"),
                                          ("Profil droit", "Côté", "profil_droit", "3"),
                                          ("Profil gauche", None, "profil_gauche", "4"),
                                          ("Dessus", "Dessus", "dessus", "5"),
                                          ("Dessous", "Dessous", "dessous", "6"),
                                          ("Contre-plongée", None, "contre_plongee", "7"),
                                          ("Plongée", None, "plongee", "Shift+7"),
                                          ("Trois-quarts arrière", None, "arriere_trois_quarts", "Shift+3")]:
            a = self._action(m, texte, lambda _=False, n=nom: self.scene.vue(n), f"Ctrl+{touche}")
            a.setStatusTip(tr("Caméra : vue {vue} (Ctrl+{touche})", vue=tr(texte).lower(), touche=touche))
            if court:
                b = QAction(tr(court), self)
                b.setToolTip(tr("Vue {vue} (Ctrl+{touche})", vue=tr(texte).lower(), touche=touche))
                b.triggered.connect(a.trigger)
                p_vue.ajouter_action(b)
            else:
                plus.addAction(a)
        m.addSeparator()
        plus.addSeparator()
        for (nom, texte), touche in zip(Scene.GROS_PLANS.items(), ("8", "9", "Shift+9", "0")):
            a = self._action(m, texte, lambda _=False, n=nom: self._gros_plan(n), f"Ctrl+{touche}")
            a.setStatusTip(tr("Caméra : {vue} (Ctrl+{touche})", vue=tr(texte).lower(), touche=touche))
            plus.addAction(a)
        p_vue.ajouter_menu(tr("Plus ▾"), plus, tr("Autres points de vue et gros plans"))
        p_aff = colonne.ajouter("Afficher")
        self.act_scrotum = QAction(tr("Scrotum"), self, checkable=True)
        self.act_scrotum.setToolTip(tr("Afficher ou masquer le scrotum (paramètre « Afficher le scrotum »)"))
        self.act_scrotum.setChecked(self.params.scrotum.present)
        self.act_scrotum.triggered.connect(self._basculer_scrotum)
        self.act_mesure = QAction(tr("Règle"), self, checkable=True)
        self.act_mesure.setToolTip(tr("Règle posée sur le dos : longueur qu'on mesurerait (pubis → pointe)"))
        self.act_mesure.setChecked(self.scene.affichage.mesure)
        self.act_mesure.toggled.connect(self._basculer_regle)
        self.act_anatomie = QAction(tr("Anatomie"), self, checkable=True)
        self.act_anatomie.setToolTip(tr("Organes internes : corps caverneux, albuginée, spongieux, urètre, vaisseaux"))
        self.act_anatomie.setChecked(self.scene.affichage.anatomie)
        self.act_anatomie.toggled.connect(lambda oui: self._basculer_case("anatomie", oui))
        self.act_coupe = QAction(tr("Coupe"), self, checkable=True)
        self.act_coupe.setToolTip(tr("Coupe sagittale : la vue « Côté » montre la face coupée"))
        self.act_coupe.setChecked(self.scene.affichage.coupe_sagittale)
        self.act_coupe.toggled.connect(lambda oui: self._basculer_case("coupe_sagittale", oui))
        menu_afficher = m.addMenu(tr("Afficher"))
        for act in (self.act_scrotum, self.act_mesure, self.act_anatomie, self.act_coupe):
            p_aff.ajouter_action(act)
            menu_afficher.addAction(act)
        # objet de comparaison : menu rapide (le réglage complet est dans Apparence › Comparer)
        menu_objet = QMenu(self)
        combo = self.panneau_rendu.w_aff["objet"]
        for i in range(combo.count()):
            act = menu_objet.addAction(combo.itemText(i))
            act.triggered.connect(lambda _=False, k=i: (combo.setCurrentIndex(k), self._montrer_comparaison()))
        self.bouton_objet = p_aff.ajouter_menu(tr("Objet ▾"), menu_objet,
                                               tr("Poser un objet familier à côté du modèle pour juger sa taille"))
        self.superpositions = colonne
        self.panneau_rendu.w_aff["mesure"].toggled.connect(self.act_mesure.setChecked)
        m.addSeparator()
        for dock in (self.dock_parametres, self.dock_schemas, self.dock_mesures):
            m.addAction(dock.toggleViewAction())
        self.act_superpositions = QAction(tr("Boutons sur la vue"), self, checkable=True)
        self.act_superpositions.setChecked(True)
        self.act_superpositions.toggled.connect(self._montrer_superpositions)
        m.addAction(self.act_superpositions)

        self.menu_favoris = mb.addMenu(tr("F&avoris"))
        self.menu_favoris.aboutToShow.connect(self._remplir_menu_favoris)
        self._remplir_menu_favoris()

        m = mb.addMenu(tr("&Aide"))
        self._action(m, "À propos", self.a_propos)

    # ------------------------------------------------------------------ réglages de l'application
    def _lire_bool(self, cle, defaut):
        v = self.reglages.value(cle, defaut)
        return v if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes", "oui")

    def definir_apercu_glissement(self, oui):
        """Aperçu allégé pendant le glissement (menu Édition et onglet Réglages restent d'accord)."""
        self.apercu_pendant_glissement = bool(oui)
        for case in (getattr(self, "act_apercu", None), self.panneau_reglages.apercu):
            if case is not None and case.isChecked() != bool(oui):
                case.setChecked(bool(oui))

    def _sur_apparence(self, theme, taille):
        apparence.appliquer(QApplication.instance(), theme, taille)
        self.panneau_schemas.toile.update()

    def retablir_disposition(self):
        self.restoreState(self._etat_initial, VERSION_DISPOSITION)
        for dock in (self.dock_parametres, self.dock_schemas, self.dock_mesures):
            dock.setFloating(False)
            dock.show()
        self.act_superpositions.setChecked(True)
        self.dock_parametres.raise_()
        self.dock_schemas.raise_()

    def _montrer_superpositions(self, oui):
        self.commandes_rotation.setVisible(oui)
        self.superpositions.setVisible(oui)

    def montrer_preferences(self):
        _montrer(self.dialogue_preferences)

    def montrer_favoris(self):
        self.panneau_favoris.actualiser()
        _montrer(self.dialogue_favoris)

    def _remplir_menu_favoris(self):
        """Menu Favoris : ajouter, gérer, puis les favoris eux-mêmes (un clic les charge)."""
        m = self.menu_favoris
        m.clear()
        self._action(m, "Ajouter aux favoris…", self.ajouter_favori, "Ctrl+D",
                     "Enregistre le modèle actuel dans les favoris")
        self._action(m, "Gérer les favoris…", self.montrer_favoris, "Ctrl+Shift+D",
                     "Vignettes, recherche, renommer, mettre à jour ou supprimer les favoris")
        favoris = self.panneau_favoris.favoris()
        if favoris:
            m.addSeparator()
        for fav in favoris[:MAX_FAVORIS_MENU]:
            a = m.addAction(fav.nom)               # nom choisi par l'utilisateur : non traduit
            a.triggered.connect(lambda _=False, x=fav: self.charger_favori(x))
        if len(favoris) > MAX_FAVORIS_MENU:
            a = m.addAction(tr("Tous les favoris ({n})…", n=len(favoris)))
            a.triggered.connect(self.montrer_favoris)

    def _sur_page(self, page):
        """Hors de l'onglet Couleurs de peau, plus de fausses couleurs ni de zone surlignée."""
        if page is not self.panneau_rendu.panneau_couleurs:
            self.panneau_rendu.quitter_couleurs()

    def redemarrer(self):
        """Relance le programme (nouvelle langue, nouvelle échelle) sur le même fichier."""
        chemin = self.chemin
        if not self.close():
            return False
        args = ["-m", "modeleur"] + ([str(chemin)] if chemin else [])
        QProcess.startDetached(sys.executable, args, str(RACINE))
        QApplication.quit()
        return True

    def _montrer_comparaison(self):
        """Onglet Apparence › Comparer au premier plan (rapports avec l'objet choisi)."""
        self.dock_parametres.show()
        self.dock_parametres.raise_()
        self.panneau.montrer_page(self.panneau_rendu)
        self.panneau_rendu.setCurrentIndex(self.panneau_rendu.count() - 1)

    def _gros_plan(self, nom):
        if not self.scene.gros_plan(nom):
            self.statusBar().showMessage(tr("Cette partie n'est pas dans le modèle affiché."), 4000)

    def _remplir_prereglages(self):
        self.menu_prereglages.clear()
        fichiers = sorted(DOSSIER_PREREGLAGES.glob("*.json")) if DOSSIER_PREREGLAGES.exists() else []
        for f in fichiers:
            a = self.menu_prereglages.addAction(f.stem.replace("_", " ").capitalize())   # nom de fichier : non traduit
            a.triggered.connect(lambda _=False, c=f: self.charger_prereglage(c))
        if not fichiers:
            a = self.menu_prereglages.addAction(tr("(aucun)"))
            a.setEnabled(False)

    def _construire_barre_etat(self):
        sb = self.statusBar()
        self.lab_info = QLabel()
        self.lab_alerte = QLabel()
        self.lab_alerte.setObjectName("alerte")
        sb.addWidget(self.lab_info)
        sb.addWidget(self.lab_alerte, 1)
        # cœur physique : état (à jour ou non), progression du calcul, arrêt
        self.lab_physique = QLabel()
        self.barre_calcul = QProgressBar()
        self.barre_calcul.setMaximumWidth(140)
        self.barre_calcul.setTextVisible(False)
        self.btn_annuler = QPushButton(tr("Annuler"))
        self.btn_annuler.clicked.connect(self.annuler_calcul)
        for w in (self.lab_physique, self.barre_calcul, self.btn_annuler):
            sb.addPermanentWidget(w)
        self.barre_calcul.hide()
        self.btn_annuler.hide()

    # ------------------------------------------------------------------ paramètres
    def _sur_valeur(self, groupe, cle, valeur):
        avant = self.params.lire(groupe, cle)
        if avant == valeur:
            return
        self.pile.push(CommandeReglage(self, groupe, cle, avant, valeur))
        if (groupe, cle) == ("scrotum", "coeur") and valeur:      # le cœur a besoin de ces deux modèles
            for g, c in REQUIS_PAR_COEUR:
                self._sur_valeur(g, c, True)

    def _sur_glissement(self, actif):
        self._glisse = actif
        if not actif:
            self.planifier()

    def appliquer_reglage(self, groupe, cle, valeur):
        v = self.params.ecrire(groupe, cle, valeur)
        self.panneau.definir(groupe, cle, v)
        self.planifier()

    def appliquer_jeu(self, params: Parametres):
        self.params = params.copie()
        self.panneau.definir_tout(self.params)
        self.planifier()

    def reinitialiser_cles(self, cles, titre="", origine=False):
        """Remet une section du panneau (liste de (groupe, clé)) à ses valeurs par défaut : celles
        fixées pour ce modèle s'il y en a, sinon (ou avec `origine`) les valeurs d'origine."""
        nouveau = self.params.copie()
        for g, c in cles:
            base = definition(g, c)["defaut"]
            nouveau.ecrire(g, c, base if origine else self.defauts_modele.get((g, c), base))
        if nouveau == self.params:
            return
        self.pile.push(CommandeJeu(self, self.params, nouveau, tr("Réinitialiser « {titre} »", titre=titre)))

    # ------------------------------------------------------------------ défauts du modèle et verrous
    def definir_defaut_modele(self, cles, titre=""):
        """Les valeurs actuelles de ces réglages deviennent le défaut de ce modèle (cible de ↺)."""
        for g, c in cles:
            self.defauts_modele[(g, c)] = self.params.lire(g, c)
        self.panneau.definir_defauts(self.defauts_modele)
        self._marquer(True)
        self.statusBar().showMessage(tr("« {titre} » : valeurs actuelles retenues comme défaut de ce modèle",
                                        titre=titre), 4000)

    def oublier_defaut_modele(self, cles, titre=""):
        for k in cles:
            self.defauts_modele.pop(tuple(k), None)
        self.panneau.definir_defauts(self.defauts_modele)
        self._marquer(True)

    def etat_modele(self) -> dict:
        """Défauts propres et sections verrouillées, tels qu'enregistrés avec le modèle."""
        defauts: dict[str, dict] = {}
        for (g, c), v in sorted(self.defauts_modele.items()):
            defauts.setdefault(g, {})[c] = v
        return {"defauts": defauts, "verrous": self.panneau.verrous()}

    def appliquer_etat_modele(self, etat: dict | None):
        """Reprend l'état lu dans un fichier ; les réglages inconnus sont ignorés, les valeurs bornées."""
        etat = etat if isinstance(etat, dict) else {}
        defauts, temoin = {}, Parametres()
        for g, d in (etat.get("defauts") or {}).items():
            if not isinstance(d, dict):
                continue
            for c, v in d.items():
                try:
                    defauts[(g, c)] = temoin.ecrire(g, c, v)
                except Exception:
                    journal.info("Défaut de modèle ignoré : %s.%s", g, c)
        self.defauts_modele = defauts
        self.panneau.definir_defauts(defauts)
        verrous = etat.get("verrous")
        self.panneau.definir_verrous(verrous if isinstance(verrous, list) else [])

    def _aller_au_reglage(self, groupe, cle):
        """Clic sur une cote des schémas : montre le curseur correspondant."""
        self.dock_parametres.show()
        self.dock_parametres.raise_()
        self.panneau.montrer(groupe, cle)

    def reinitialiser_groupe(self, groupe):
        nouveau = self.params.copie()
        setattr(nouveau, groupe, GROUPES[groupe]())
        self.pile.push(CommandeJeu(self, self.params, nouveau, tr("Réinitialiser « {titre} »", titre=titre_groupe(groupe))))

    def planifier(self):
        self.panneau_schemas.definir_params(self.params)
        self._maj_sans_effet()
        self._minuteur.start()

    def _basculer_scrotum(self, oui):
        self._sur_valeur("scrotum", "present", bool(oui))

    def _basculer_regle(self, oui):
        case = self.panneau_rendu.w_aff["mesure"]
        if case.isChecked() != oui:
            case.setChecked(oui)           # passe par le panneau : même chemin que la case à cocher

    def _basculer_case(self, cle, oui):
        case = self.panneau_rendu.w_aff[cle]
        if case.isChecked() != oui:
            case.setChecked(oui)

    def _synchroniser_barre(self):
        aff = self.scene.affichage
        for act, v in ((self.act_scrotum, self.params.scrotum.present), (self.act_mesure, aff.mesure),
                       (self.act_anatomie, aff.anatomie), (self.act_coupe, aff.coupe_sagittale)):
            act.blockSignals(True)
            act.setChecked(bool(v))
            act.blockSignals(False)

    # ------------------------------------------------------------------ reconstruction
    # La géométrie se calcule dans un fil de travail : la fenêtre reste fluide (curseurs, vue)
    # pendant le calcul et affiche le dernier résultat dès qu'il est prêt. Les demandes arrivées
    # pendant un calcul sont fusionnées : seule la plus récente est calculée ensuite.
    def _reconstruire(self, recentrer=False):
        p = self.params.copie()                  # le fil de travail ne voit jamais les réglages bouger
        p.scrotum.coeur = False                  # le cœur physique ne se calcule qu'à la demande (F5)
        self._synchroniser_barre()               # annuler/rétablir : la barre suit tout de suite
        apercu = self._glisse and self.apercu_pendant_glissement and self._derniere_duree > 25.0
        if apercu:
            m = p.maillage
            m.resolution_angulaire = max(32, m.resolution_angulaire // 2)
            m.resolution_axiale = max(60, m.resolution_axiale // 2)
            m.resolution_scrotum = max(8, m.resolution_scrotum // 2)
        if self._occupe:
            recentrer = recentrer or (self._en_attente is not None and self._en_attente[2])
            self._en_attente = (p, apercu, recentrer)
            return
        self._lancer((p, apercu, recentrer))

    def _lancer(self, demande):
        self._occupe = True
        self._file.put(demande)

    def _travailler(self):
        """Boucle du fil de travail (un seul fil : les caches de la géométrie ne sont jamais
        utilisés par deux calculs à la fois)."""
        while True:
            demande = self._file.get()
            if demande is None:
                return
            p, apercu, _ = demande
            t0 = time.perf_counter()
            suivi.demarrer()
            try:
                res = (construire_modele(p, apercu=apercu), None)
            except suivi.Annulation:
                res = (None, ANNULE)
            except Exception as exc:  # le programme ne doit jamais tomber sur un réglage
                res = (None, (str(exc), traceback.format_exc()))   # sans les cadres de pile
            # le résultat passe par un attribut, pas par le signal : un objet Python transmis
            # d'un fil à l'autre par un signal Qt n'est pas toujours libéré (fuite mémoire)
            with self._verrou:
                self._resultat = (demande, res, time.perf_counter() - t0)
            del res, demande, p
            self._signaux.fini.emit()

    # ------------------------------------------------------------------ cœur physique
    def _cle_reglages(self, p=None):
        """Réglages sans l'interrupteur du cœur : mêmes réglages → même paire avant / après."""
        d = (p or self.params).vers_dict()
        d["scrotum"] = {k: v for k, v in d["scrotum"].items() if k != "coeur"}
        return json.dumps(d, sort_keys=True)

    def _memoriser(self, p, modele, physique):
        cle = self._cle_reglages(p)
        if self._paire.get("cle") != cle:
            self._paire = {"cle": cle}
        self._paire["physique" if physique else "ancien"] = modele
        self._sorte_affichee = "physique" if physique else "ancien"

    def _maj_sans_effet(self):
        raisons = {}
        if self.params.scrotum.coeur:
            for k in SANS_EFFET_AVEC_COEUR:
                raisons[k] = tr("Sans effet avec le cœur physique.")
            for k in REQUIS_PAR_COEUR:
                raisons[k] = tr("Nécessaire au cœur physique.")
            for k in INCLUS_DANS_COEUR:
                raisons[k] = tr("Compris dans le cœur physique : la peau de la verge et le prépuce y sont simulés.")
        self.panneau.definir_sans_effet(raisons)
        self._maj_etat_physique()

    def _maj_etat_physique(self):
        if self._calcul_physique:
            return
        if not self.params.scrotum.coeur:
            texte = ""
        elif self._sorte_affichee == "physique" and self._paire.get("cle") == self._cle_reglages():
            texte = tr("Physique à jour")
        else:
            texte = tr("Physique non à jour — Calculer (F5)")
        self.lab_physique.setText(texte)

    def calculer_physique(self):
        """Lance le calcul du cœur physique avec les réglages actuels (suivi et arrêt dans la
        barre d'état). Le modèle affiché reste en place jusqu'au résultat."""
        if not self.params.scrotum.coeur:
            self.statusBar().showMessage(tr("Cochez « Cœur physique » (onglet Physique) pour calculer."), 5000)
            return
        if self._calcul_physique:
            return
        self._minuteur.stop()
        p = self.params.copie()
        self._calcul_physique = True
        self.barre_calcul.setRange(0, 0)
        self.barre_calcul.show()
        self.btn_annuler.show()
        self.btn_annuler.setEnabled(True)
        self.lab_physique.setText(tr("Calcul physique…"))
        self._minuteur_suivi.start()
        demande = (p, False, False)
        if self._occupe:
            self._en_attente = demande
        else:
            self._lancer(demande)

    def annuler_calcul(self):
        suivi.annuler()
        self.btn_annuler.setEnabled(False)

    def _fin_calcul_physique(self):
        self._calcul_physique = False
        self._minuteur_suivi.stop()
        self.barre_calcul.hide()
        self.btn_annuler.hide()

    def _maj_suivi(self):
        e = suivi.lire()
        if e["passes"]:
            self.barre_calcul.setRange(0, e["passes"])
            self.barre_calcul.setValue(e["passe"])
            texte = tr("Calcul physique : passe {k}/{n}", k=e["passe"], n=e["passes"])
            if e["ecart"] is not None:
                texte += " · " + tr("écart d'axe {deg}°", deg=f"{np.degrees(e['ecart']):.1f}")
            self.lab_physique.setText(texte)

    def basculer_avant_apres(self):
        """Montre l'autre modèle (ancien ↔ cœur physique) pour les mêmes réglages ; le calcule
        s'il n'est pas en mémoire."""
        if not self.params.scrotum.coeur:
            self.statusBar().showMessage(tr("Cochez « Cœur physique » (onglet Physique) pour comparer."), 5000)
            return
        cible = "ancien" if self._sorte_affichee == "physique" else "physique"
        a_jour = self._paire.get("cle") == self._cle_reglages()
        if a_jour and cible in self._paire:
            self._sorte_affichee = cible
            self._afficher_modele(self._paire[cible], False, False, 0.0)
            self._maj_etat_physique()
            self.statusBar().showMessage(tr("Affiché : cœur physique") if cible == "physique"
                                         else tr("Affiché : ancien modèle"), 4000)
        elif cible == "physique":
            self.calculer_physique()
        else:
            self.planifier()

    def construction_en_cours(self):
        return self._occupe or self._en_attente is not None or self._minuteur.isActive()

    def attendre_modele(self, delai=60.0):
        """Attend que le modèle affiché corresponde aux réglages (calcul en cours terminé)."""
        if self._minuteur.isActive():
            self._minuteur.stop()
            self._reconstruire()
        fin = time.perf_counter() + delai
        while self.construction_en_cours() and time.perf_counter() < fin:
            QApplication.processEvents()
            time.sleep(0.002)

    def _sur_construit(self):
        with self._verrou:
            resultat, self._resultat = self._resultat, None
        if resultat is None:
            return
        (p, apercu, recentrer), (modele, erreur), duree = resultat
        self._occupe = False
        suivante, self._en_attente = self._en_attente, None
        physique = bool(p.scrotum.coeur) and not apercu
        if physique:
            self._fin_calcul_physique()
        if erreur is ANNULE:
            self.statusBar().showMessage(tr("Calcul physique annulé (modèle précédent conservé)."), 5000)
        elif erreur is not None:
            exc, trace = erreur
            journal.error("Échec de reconstruction : %s\n%s", exc, trace)
            self.lab_alerte.setText(tr("Erreur de construction : {exc} (dernier modèle conservé)", exc=exc))
        elif suivante is None or not suivante[1] or apercu:
            # (un calcul complet périmé reste affiché tant que le suivant n'est qu'un aperçu)
            if not apercu:
                self._memoriser(p, modele, physique)
            self._afficher_modele(modele, apercu, recentrer or (suivante is not None and suivante[2]), duree)
            self._maj_etat_physique()
        if suivante is not None:
            self._lancer(suivante)

    def _afficher_modele(self, modele, apercu, recentrer, duree):
        t1 = time.perf_counter()
        try:
            self.scene.afficher(modele, recentrer=recentrer)
        except Exception as exc:  # noqa: BLE001
            journal.error("Échec d'affichage : %s\n%s", exc, traceback.format_exc())
            self.lab_alerte.setText(tr("Erreur d'affichage : {exc}", exc=exc))
            return
        t2 = time.perf_counter()
        t0 = t1 - duree
        if not apercu:
            self._derniere_duree = (t1 - t0) * 1000
        self.modele = modele
        self._qualite = {}
        self.panneau_rendu.definir_mesures(modele.mesures)
        self._synchroniser_barre()
        sep = "\u202f" if langue() == "fr" else ","
        info = tr("{sommets} sommets · {faces} faces · géométrie {geo} ms · affichage {aff} ms",
                  sommets=f"{modele.nb_sommets:,}".replace(",", sep), faces=f"{modele.nb_faces:,}".replace(",", sep),
                  geo=f"{(t1 - t0) * 1000:.0f}", aff=f"{(t2 - t1) * 1000:.0f}")
        self.lab_info.setText(info + (" · " + tr("aperçu allégé") if apercu else ""))
        self.lab_alerte.setText("  ".join(modele.remarques))     # déjà traduites par le moteur
        if not apercu:
            self._minuteur_mesures.start()

    def _maj_mesures(self):
        if self.modele is None or not self.dock_mesures.isVisible():
            return
        lignes = list(self.modele.mesures.items()) + list(self._qualite.items())
        self.table.setRowCount(len(lignes))
        for i, (nom, v) in enumerate(lignes):
            unite = ""
            if isinstance(v, float):
                if "Volume" in nom:
                    unite = " cm³"
                elif "Aire" in nom:
                    unite = " cm²"
                elif "°" in nom or "Rapport" in nom or "forme" in nom.lower():
                    unite = ""
                else:
                    unite = " cm"
                texte = f"{v:.2f}{unite}" if abs(v) != float("inf") else tr("∞ (axe droit)")
            else:
                texte = str(v)
            self.table.setItem(i, 0, QTableWidgetItem(_nom_mesure(nom)))
            it = QTableWidgetItem(texte)
            it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(i, 1, it)

    def analyser_qualite(self):
        if self.modele is None:
            return
        q = {}
        for nom, piece in self.modele.pieces.items():
            b = bilan_qualite(piece)
            q[f"[{nom}] maillage fermé"] = tr("oui") if b["aretes_non_manifold"] == 0 else \
                tr("non ({n} arêtes)", n=b["aretes_non_manifold"])
            q[f"[{nom}] triangles"] = b["triangles"]
            q[f"[{nom}] forme minimale (1 = équilatéral)"] = round(b["forme_min"], 3)
            q[f"[{nom}] forme médiane"] = round(b["forme_mediane"], 3)
            q[f"[{nom}] angle dièdre max (°)"] = round(b["diedre_max"], 1)
            q[f"[{nom}] angle dièdre 99e centile (°)"] = round(b["diedre_p99"], 1)
        self._qualite = q
        self._maj_mesures()

    # ------------------------------------------------------------------ fichiers
    @property
    def nom(self) -> str:
        """Nom du modèle : celui du fichier ou du favori, sinon un prénom tiré au hasard."""
        if not self._nom:
            self._nom = FV.nom_aleatoire(getattr(self, "dossier_favoris", None) or Path("."))
            self._nom_au_hasard = True
        return self._nom

    @nom.setter
    def nom(self, valeur):
        self._nom = valeur
        self._nom_au_hasard = False

    @property
    def nom_au_hasard(self) -> bool:
        """Vrai tant que le modèle porte le prénom tiré au hasard à sa création (ou par Ctrl+R)."""
        self.nom                                # tire le prénom s'il n'existe pas encore
        return getattr(self, "_nom_au_hasard", True)

    def changer_prenom(self):
        """Nouveau prénom tiré au hasard (modèle pas encore enregistré dans un fichier)."""
        self.nom = FV.nom_aleatoire(self.dossier_favoris, sauf=self.nom)
        self._nom_au_hasard = True
        self._titre()
        self.statusBar().showMessage(tr("Nom du modèle : {nom}", nom=self.nom), 4000)

    def _titre(self):
        nom = self.chemin.name if self.chemin else self.nom
        self.setWindowTitle(f"{tr('Modeleur anatomique 3D')} {__version__} — {nom}{' *' if self.modifie else ''}")

    def _marquer(self, modifie=True):
        self.modifie = modifie
        self._titre()

    def _peut_abandonner(self):
        if not self.modifie or not self.confirmer_fermeture:
            return True
        r = QMessageBox.question(self, tr("Modifications non enregistrées"),
                                 tr("Enregistrer les modifications avant de continuer ?"),
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.enregistrer()
        return r == QMessageBox.Discard

    def nouveau(self):
        if not self._peut_abandonner():
            return
        self.pile.push(CommandeJeu(self, self.params, Parametres(), tr("Valeurs par défaut")))
        self.appliquer_etat_modele(None)        # nouveau modèle : ni défaut propre ni verrou
        self.chemin = None
        self.nom = None                         # nouveau prénom au prochain affichage
        self.pile.setClean()
        self._marquer(False)

    def ouvrir_dialogue(self):
        if not self._peut_abandonner():
            return
        c, _ = QFileDialog.getOpenFileName(self, tr("Ouvrir des paramètres"), self.dossier, tr("Paramètres (*.json)"))
        if c:
            self.ouvrir(c)

    def ouvrir(self, chemin, est_prereglage=False):
        try:
            params, etat, remarques = parametres_json.charger(chemin)
        except Exception as exc:
            QMessageBox.critical(self, tr("Ouverture impossible"), f"{chemin}\n\n{exc}")
            return False
        self.pile.push(CommandeJeu(self, self.params, params, tr("Ouvrir {nom}", nom=Path(chemin).name)))
        self.appliquer_etat_modele((etat or {}).pop("modele", None))
        if etat:
            try:
                self.scene.importer_etat(etat)
                self.panneau_rendu.synchroniser()
            except Exception as exc:
                remarques.append(tr("Réglages de scène ignorés : {exc}", exc=exc))
        if est_prereglage:                     # nouveau modèle tiré d'un préréglage
            self.chemin, self.nom = None, None
        else:
            self.chemin = Path(chemin)
            self.nom = self.chemin.stem
            self.dossier = str(self.chemin.parent)
            self.reglages.setValue("dossier", self.dossier)
            self.pile.setClean()
            self._marquer(False)
        if remarques:
            QMessageBox.information(self, tr("Remarques au chargement"), "\n".join(remarques))
        return True

    # ------------------------------------------------------------------ favoris
    def _contenu_favori(self):
        """Matériau, mesures et image de la vue courante, pour un favori."""
        from dataclasses import asdict
        try:
            image = self.vue3d.screenshot(None, return_img=True)
        except Exception:                      # vue non affichable : favori sans vignette
            image = None
        mesures = self.modele.mesures if self.modele is not None else {}
        return asdict(self.scene.materiau), mesures, image

    def ajouter_favori(self, nom=None):
        if not isinstance(nom, str):
            defaut = self.nom
            nom, ok = demander_nom(self, tr("Ajouter aux favoris"),
                                   tr("Nom du favori (laisser vide : prénom tiré au hasard) :"), defaut,
                                   self.dossier_favoris)
            if not ok:
                return None
        nom = nom.strip() or FV.nom_aleatoire(self.dossier_favoris)
        self.attendre_modele()                  # le modèle affiché doit correspondre aux paramètres
        materiau, mesures, image = self._contenu_favori()
        try:
            fav = FV.ajouter(self.dossier_favoris, nom, self.params, materiau, mesures, image, self.etat_modele())
        except Exception as exc:
            QMessageBox.critical(self, tr("Favori non enregistré"), str(exc))
            return None
        if self.chemin is None:                 # le modèle prend le nom de son favori
            self.nom = nom
            self._titre()
        self.panneau_favoris.actualiser(fav.chemin)
        self.statusBar().showMessage(tr("Ajouté aux favoris : {nom}", nom=nom), 4000)
        return fav

    def ajouter_favori_rapide(self):
        """Bouton ★ : ajoute le modèle sous son nom ; le demande s'il porte encore son prénom
        tiré au hasard."""
        return self.ajouter_favori() if self.nom_au_hasard else self.ajouter_favori(self.nom)

    def charger_favori(self, fav):
        try:
            params, materiau, remarques, etat_modele = FV.charger(fav, avec_modele=True)
        except Exception as exc:
            QMessageBox.critical(self, tr("Favori illisible"), f"{fav.nom} : {exc}")
            return False
        self.pile.push(CommandeJeu(self, self.params, params, tr("Favori « {nom} »", nom=fav.nom)))
        self.appliquer_etat_modele(etat_modele)
        self.chemin, self.nom = None, fav.nom
        if materiau and self.panneau_favoris.case_peau.isChecked():
            from dataclasses import fields
            from ..rendu.scene import Materiau
            noms = {f.name for f in fields(Materiau)}
            self.scene.appliquer_materiau(**{k: v for k, v in materiau.items() if k in noms})
            self.panneau_rendu.synchroniser()
        self._marquer(True)
        self.statusBar().showMessage(tr("Favori chargé : {nom}", nom=fav.nom), 4000)
        if remarques:
            journal.info("Favori %s : %s", fav.nom, " ; ".join(remarques))
        return True

    def mettre_a_jour_favori(self, fav):
        self.attendre_modele()
        materiau, mesures, image = self._contenu_favori()
        fav = FV.remplacer(fav, self.params, materiau, mesures, image, self.etat_modele())
        self.panneau_favoris.actualiser(fav.chemin)
        self.statusBar().showMessage(tr("Favori mis à jour : {nom}", nom=fav.nom), 4000)
        return fav

    def charger_prereglage(self, chemin):
        self.ouvrir(chemin, est_prereglage=True)
        self._marquer(True)

    def enregistrer(self):
        if self.chemin is None:
            return self.enregistrer_sous()
        try:
            parametres_json.enregistrer(self.chemin, self.params, self.scene.exporter_etat(), self.etat_modele())
        except Exception as exc:
            QMessageBox.critical(self, tr("Enregistrement impossible"), str(exc))
            return False
        self.pile.setClean()
        self._marquer(False)
        self.statusBar().showMessage(tr("Enregistré : {chemin}", chemin=self.chemin), 4000)
        return True

    def enregistrer_sous(self):
        defaut = str(self.chemin or Path(self.dossier) / f"{FV._slug(self.nom) or 'modele'}.json")
        c, _ = QFileDialog.getSaveFileName(self, tr("Enregistrer les paramètres"), defaut, tr("Paramètres (*.json)"))
        if not c:
            return False
        self.chemin = Path(c).with_suffix(".json")
        self.dossier = str(self.chemin.parent)
        self.reglages.setValue("dossier", self.dossier)
        return self.enregistrer()

    def _nom_base(self):
        return self.chemin.stem if self.chemin else (FV._slug(self.nom) or "modele")

    def exporter_maillage(self):
        self.attendre_modele()
        if self.modele is None:
            return
        dlg = DialogueMaillage(list(self.modele.pieces), self.dossier, self._nom_base(), self)
        if dlg.exec() != DialogueMaillage.Accepted:
            return
        c = dlg.choix()
        pieces = [self.modele.pieces[n] for n in c["pieces"]]
        if not pieces:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if c["format"] == "obj":
                bilan = maillages.exporter_obj(c["chemin"], pieces, echelle=c["echelle"])
            else:
                bilan = maillages.exporter_stl(c["chemin"], pieces, echelle=c["echelle"])
        except Exception as exc:
            QMessageBox.critical(self, tr("Export impossible"), str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.dossier = str(Path(c["chemin"]).parent)
        self.statusBar().showMessage(tr("Exporté : {chemin} ({bilan})", chemin=c["chemin"], bilan=bilan), 6000)

    def capture_rapide(self):
        c, _ = QFileDialog.getSaveFileName(self, tr("Capture de la vue"), str(Path(self.dossier) / f"{self._nom_base()}.png"),
                                           "PNG (*.png)")
        if c:
            self.vue3d.screenshot(c)
            self.statusBar().showMessage(tr("Capture : {chemin}", chemin=c), 4000)

    def exporter_images(self):
        self.attendre_modele()
        if self.modele is None:
            return
        dlg = DialogueImages(self.dossier, self._nom_base(), self)
        if dlg.exec() != DialogueImages.Accepted:
            return
        c = dlg.choix()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ecrits = exporter_vues(self.modele, self.scene, c)
        except Exception as exc:
            journal.error("Export d'images : %s\n%s", exc, traceback.format_exc())
            QMessageBox.critical(self, tr("Export impossible"), str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(tr("{n} images écrites dans {dossier}", n=len(ecrits), dossier=c["dossier"]), 6000)

    def a_propos(self):
        QMessageBox.about(self, tr("À propos"),
                          f"<b>{tr('Modeleur anatomique 3D')}</b> {__version__}<br>"
                          + tr("Modèle paramétrique : surface balayée le long d'un axe à repère de Bishop, "
                               "méridiens composés de splines, superellipses et transitions C∞.") + "<br>"
                          + tr("Python · NumPy · SciPy · VTK · PyVista · PySide6 — fonctionne entièrement en local."))

    # ------------------------------------------------------------------ glisser-déposer, fermeture
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            c = url.toLocalFile()
            ext = Path(c).suffix.lower()
            if ext == ".json":
                if self._peut_abandonner():
                    self.ouvrir(c)
            elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
                self.panneau_rendu._appliquer_reference(chemin=c, visible=True)
                self._marquer(True)

    def closeEvent(self, e):
        if not self._peut_abandonner():
            e.ignore()
            return
        self.reglages.setValue("geometrie", self.saveGeometry())
        self.reglages.setValue("etat_fenetre", self.saveState(VERSION_DISPOSITION))
        self.reglages.setValue("dossier", self.dossier)
        self._minuteur.stop()
        self._minuteur_mesures.stop()
        self._en_attente = None
        self._file.put(None)                     # arrêt du fil de travail
        # la pile d'annulation émet encore un signal en se détruisant : on le débranche
        try:
            self.pile.cleanChanged.disconnect()
        except (RuntimeError, TypeError):
            pass
        self.vue3d.close()
        e.accept()


def _nom_mesure(nom: str) -> str:
    """Nom d'une mesure dans la langue de l'interface (« [pièce] libellé » compris)."""
    if nom.startswith("[") and "] " in nom:
        piece, reste = nom[1:].split("] ", 1)
        return f"[{tr(piece)}] {tr(reste)}"
    return tr(nom)


# =========================================================================== export de vues
def exporter_vues(modele, scene, choix) -> list[Path]:
    """Rend les vues demandées hors écran avec les réglages de la scène affichée.

    Une scène hors écran est construite à partir de l'état de la scène affichée : le
    rendu ne dépend donc pas de la taille de la fenêtre et n'interrompt pas l'affichage.
    """
    import pyvista as pv

    dossier = Path(choix["dossier"])
    dossier.mkdir(parents=True, exist_ok=True)
    etat = scene.exporter_etat()
    ecrits = []
    largeur, hauteur = choix["taille"]
    for nom in choix["vues"]:
        prefixe = f"{choix['prefixe']}_{nom}"
        pl = pv.Plotter(off_screen=True, window_size=(largeur, hauteur))
        try:
            sc = Scene(pl)
            sc.importer_etat(etat)
            sc.afficher(modele)
            if nom == "courante":
                fimages.appliquer_camera(pl.camera, etat["camera"])
            else:
                sc.vue(nom)
            cam = fimages.etat_camera(pl.camera)
            if choix["rendu"]:
                chemin = dossier / f"{prefixe}.png"
                pl.screenshot(str(chemin), transparent_background=choix["transparent"])
                ecrits.append(chemin)
        finally:
            pl.close()
        if choix["profondeur"] or choix["normales"] or choix["masque"]:
            ecrits += fimages.rendre_cartes(modele, cam, (largeur, hauteur), dossier, prefixe,
                                            profondeur=choix["profondeur"], normales=choix["normales"],
                                            masque=choix["masque"])
    return ecrits
