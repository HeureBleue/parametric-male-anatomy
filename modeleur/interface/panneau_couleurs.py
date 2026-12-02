"""Onglet Couleurs : emplacements de couleur de peau et zones de la peau qui les utilisent.

* Emplacements « Couleur de peau n°k » : les trois premiers sont les couleurs Peau, Gland et
  Scrotum du matériau ; on en ajoute ou retire d'autres. Un emplacement dérivé (n°4, plis du
  scrotum) suit la couleur dont il dérive tant qu'on ne l'a pas choisie (↺ l'y ramène).
* Zones (donnees/zones_couleur.json) : pour chacune, l'emplacement utilisé et la netteté de son
  bord (0 % : long dégradé, 100 % : coupure franche). Survoler une ligne surligne la zone en
  3D ; « Afficher les zones » peint chaque zone d'une couleur repère.

Tout passe par `Scene.appliquer_materiau` : les zones sont enregistrées avec le matériau
(fichiers, favoris) et l'annulation des réglages de scène reste la même.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtWidgets import (QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QToolButton, QVBoxLayout, QWidget)

from ..i18n import tr
from ..rendu import zones as Z
from .widgets import BoutonCouleur, Case, Curseur


def _aide(texte):
    lab = QLabel(texte)
    lab.setWordWrap(True)
    lab.setObjectName("aide")
    return lab


class _Survol(QObject):
    """Filtre d'évènements : entrée / sortie de la souris sur la ligne d'une zone."""

    def __init__(self, rappel, zid, parent):
        super().__init__(parent)
        self.rappel, self.zid = rappel, zid

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Enter:
            self.rappel(self.zid)
        elif ev.type() == QEvent.Leave:
            self.rappel(None)
        return False


class PanneauCouleurs(QScrollArea):
    reglageScene = Signal()       # un réglage de matériau a changé (fichier « modifié »)
    couleursBaseChangees = Signal()   # peau, gland ou scrotum : l'onglet Matériau doit suivre

    def __init__(self, scene, parent=None):
        super().__init__(parent)
        self.scene = scene
        self.setWidgetResizable(True)
        page = QWidget()
        self.lay = QVBoxLayout(page)
        self.lay.setContentsMargins(8, 8, 8, 8)
        self.lay.addWidget(_aide(tr(
            "La peau est partagée en zones, indépendantes des parties du modèle. Chaque zone prend la "
            "couleur d'un emplacement ; la netteté règle la jonction avec ce qu'elle recouvre "
            "(0 % : long dégradé, 100 % : coupure franche). Survoler une zone la surligne en 3D.")))
        self.case_zones = Case(tr("Afficher les zones (couleurs repères)"), scene.zones_visibles)
        self.case_zones.valeurChangee.connect(lambda v: self.scene.montrer_zones(visibles=v))
        self.lay.addWidget(self.case_zones)
        self.boite_emp = QGroupBox(tr("Emplacements de couleur"))
        self.grille_emp = QGridLayout(self.boite_emp)
        self.lay.addWidget(self.boite_emp)
        self.boite_zones = QGroupBox(tr("Zones de la peau"))
        self.grille_zones = QGridLayout(self.boite_zones)
        self.grille_zones.setColumnStretch(2, 1)
        self.lay.addWidget(self.boite_zones)
        self.lay.addStretch(1)
        self.setWidget(page)
        self.w_emp: dict[int, BoutonCouleur] = {}
        self.w_zone: dict[str, tuple[QComboBox, Curseur | None]] = {}
        self._filtres = []
        self.synchroniser()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _vider(grille):
        while grille.count():
            w = grille.takeAt(0).widget()
            if w is not None:
                w.deleteLater()

    def synchroniser(self):
        """Reconstruit les lignes d'après le matériau de la scène."""
        mt = self.scene.materiau
        self.case_zones.definir(self.scene.zones_visibles)
        self._vider(self.grille_emp)
        self.w_emp.clear()
        nb = Z.nombre_emplacements(mt)
        nb_base = len(Z.emplacements_de_base())
        for k in range(1, nb + 1):
            role = Z.nom_emplacement(k)
            texte = tr("Couleur de peau n°{k}", k=k) + (f" · {tr(role)}" if role else "")
            self.grille_emp.addWidget(QLabel(texte), k, 0)
            b = BoutonCouleur(Z.couleur_emplacement(mt, k))
            b.couleurChangee.connect(lambda c, k=k: self._couleur(k, c))
            self.grille_emp.addWidget(b, k, 1)
            self.w_emp[k] = b
            if Z.emplacement_auto(mt, k):
                b.setToolTip(tr("Couleur dérivée automatiquement ; cliquer pour en choisir une"))
            elif k <= nb_base and "derive" in Z.emplacements_de_base()[k - 1]:
                raz = QToolButton()
                raz.setText("↺")
                raz.setToolTip(tr("Revenir à la couleur dérivée"))
                raz.clicked.connect(lambda _=False, k=k: self._couleur(k, ""))
                self.grille_emp.addWidget(raz, k, 2)
            if k > nb_base:
                sup = QToolButton()
                sup.setText("✕")
                sup.setToolTip(tr("Retirer cet emplacement (ses zones reprennent la couleur du dessous)"))
                sup.clicked.connect(lambda _=False, k=k: self.retirer_emplacement(k))
                self.grille_emp.addWidget(sup, k, 2)
        ajout = QPushButton(tr("Ajouter un emplacement"))
        ajout.clicked.connect(self.ajouter_emplacement)
        self.grille_emp.addWidget(ajout, nb + 1, 0, 1, 3)

        self._vider(self.grille_zones)
        self.w_zone.clear()
        for f in self._filtres:
            f.deleteLater()
        self._filtres = []
        choix = [tr("Couleur du dessous")] + [tr("Couleur de peau n°{k}", k=k) for k in range(1, nb + 1)]
        for i, z in enumerate(Z.zones()):
            zid = z["id"]
            ligne = QWidget()
            hl = QHBoxLayout(ligne)
            hl.setContentsMargins(0, 0, 0, 0)
            pastille = QLabel("■")
            pastille.setStyleSheet(f"color: {z['repere']}; font-size: 15px;")
            hl.addWidget(pastille)
            nom = QLabel(tr(z["nom"]))
            nom.setWordWrap(True)
            hl.addWidget(nom, 1)
            combo = QComboBox()
            combo.addItems(choix)
            combo.setCurrentIndex(Z.emplacement_de(mt, zid))
            combo.setToolTip(tr("« Couleur du dessous » : la zone garde la couleur de ce qu'elle recouvre"))
            combo.currentIndexChanged.connect(lambda j, zid=zid: self._emplacement(zid, j))
            nette = None
            if z["type"] != "partout":
                nette = Curseur({"type": "float", "mini": 0.0, "maxi": 100.0, "pas": 1.0, "unite": "%",
                                 "defaut": round(100 * z["nettete"])})
                nette.definir(round(100 * Z.nettete_de(mt, zid)))
                nette.setToolTip(tr("Netteté de la jonction : 0 % long dégradé, 100 % coupure franche"))
                nette.valeurChangee.connect(lambda v, zid=zid: self._nettete(zid, v / 100.0))
            self.grille_zones.addWidget(ligne, 2 * i, 0, 1, 3)
            self.grille_zones.addWidget(combo, 2 * i + 1, 0)
            if nette is not None:
                self.grille_zones.addWidget(nette, 2 * i + 1, 1, 1, 2)
            for w in (ligne, combo, nette):
                if w is not None:
                    f = _Survol(self._survol, zid, self)
                    w.installEventFilter(f)
                    self._filtres.append(f)
            self.w_zone[zid] = (combo, nette)

    # ------------------------------------------------------------------ actions
    def _appliquer(self, **changes):
        self.scene.appliquer_materiau(**changes)
        self.reglageScene.emit()

    def _couleur(self, k, c):
        base = Z.emplacements_de_base()
        if k <= len(base) and "champ" in base[k - 1]:
            self._appliquer(**{base[k - 1]["champ"]: c})
            self.couleursBaseChangees.emit()
        else:
            sup = list(self.scene.materiau.emplacements_sup)
            i = k - Z.nombre_emplacements(self.scene.materiau) + len(sup) - 1
            sup[i] = c
            self._appliquer(emplacements_sup=sup)
        self.synchroniser()

    def ajouter_emplacement(self):
        mt = self.scene.materiau
        self._appliquer(emplacements_sup=list(mt.emplacements_sup) + [Z.couleur_emplacement(mt, 1)])
        self.synchroniser()

    def retirer_emplacement(self, k):
        mt = self.scene.materiau
        champs = Z.nombre_emplacements(mt) - len(mt.emplacements_sup)
        sup = list(mt.emplacements_sup)
        del sup[k - champs - 1]
        zones = {}
        for zid in Z.ids():
            e = Z.emplacement_de(mt, zid)
            zones[zid] = 0 if e == k else (e - 1 if e > k else e)
        self._appliquer(emplacements_sup=sup, zones=zones)
        self.synchroniser()

    def _emplacement(self, zid, k):
        zones = dict(self.scene.materiau.zones)
        zones[zid] = int(k)
        self._appliquer(zones=zones)

    def _nettete(self, zid, v):
        nettete = dict(self.scene.materiau.nettete)
        nettete[zid] = float(v)
        self._appliquer(nettete=nettete)

    def _survol(self, zid):
        if zid != self.scene.zone_survolee:
            self.scene.montrer_zones(survol=zid)
