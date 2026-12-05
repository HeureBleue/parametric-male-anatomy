"""Panneau des paramètres du modèle : un onglet par partie du corps, des sections courtes.

Les curseurs sont construits automatiquement depuis `parametres.py` (bornes, unités, aide) ;
leur rangement vient de `organisation.py`. Le survol d'un réglage est signalé
(`reglageSurvole`) : l'onglet « Schémas » montre alors la cote correspondante.

Chaque section a, à droite de son titre : un cadenas qui bloque ses réglages, une épingle qui
fixe ses valeurs actuelles comme « défaut de ce modèle » (que ↺ rétablit ensuite ; son menu
remet aussi les valeurs d'origine) et ↺. Défauts du modèle et verrous sont tenus par la fenêtre
et enregistrés avec le modèle.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QFormLayout, QHBoxLayout, QLineEdit, QMenu, QPushButton, QScrollArea, QTabWidget,
                               QToolButton, QVBoxLayout, QWidget)

from .. import parametres as P
from ..i18n import tr
from .organisation import ONGLETS, POSTURES
from .widgets import Case, Curseur, Section, etiquette, icone_cadenas, icone_epingle

COULEUR_ICONE, COULEUR_ACTIVE = "#9aa4b2", "#e3a63b"


def _aide(meta):
    """Infobulle : repère du schéma, notation, puis explication."""
    tete = " · ".join(x for x in (tr("Schéma {cote}", cote=meta["cote"]) if meta.get("cote") else "",
                                  P.notation_texte(meta)) if x)
    return f"{tete}\n{meta.get('aide', '')}".strip() if tete else meta.get("aide", "")


def _libelle(meta):
    """Libellé en texte enrichi : nom suivi de la notation du schéma (ou du repère), en bleu."""
    n = P.notation_html(meta) or (meta.get("cote") or "")
    return f"{meta['libelle']}&nbsp;&nbsp;<span style='color:#7db7f0'>{n}</span>" if n else meta["libelle"]


class _Survol(QObject):
    """Filtre d'événements : entrée / sortie de la souris sur la ligne d'un réglage."""

    def __init__(self, panneau, cle):
        super().__init__(panneau)
        self.panneau, self.cle = panneau, cle

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Enter:
            self.panneau._entrer(self.cle)
        elif ev.type() == QEvent.Leave:
            self.panneau._sortir()
        return False


class PanneauParametres(QWidget):
    valeurModifiee = Signal(str, str, object)   # groupe, clé, valeur
    glissement = Signal(bool)
    reglagesReinitialises = Signal(list, str)   # [(groupe, clé)], titre de la section
    reglageSurvole = Signal(str, str)           # groupe, clé ("", "" : plus rien sous la souris)
    reglagesOrigine = Signal(list, str)         # remettre aux valeurs d'origine (pas celles du modèle)
    defautModeleDemande = Signal(list, str)     # fixer les valeurs actuelles comme défaut du modèle
    defautModeleOublie = Signal(list, str)
    verrouChange = Signal(str, bool)            # titre de la section, verrouillée
    calculDemande = Signal()                    # bouton « Calculer » (cœur physique)
    comparaisonDemandee = Signal()              # bouton « Avant / après »

    def __init__(self, parent=None):
        super().__init__(parent)
        self.widgets: dict[tuple[str, str], QWidget] = {}
        self.lignes: dict[tuple[str, str], tuple] = {}
        self.sections: dict[str, Section] = {}
        self.textes: dict[tuple[str, str], str] = {}     # texte brut pour la recherche
        self._place: dict[tuple[str, str], tuple[int, str]] = {}   # onglet, section
        self._titres_onglets: list[str] = []
        self._zones: list[QScrollArea] = []
        self._survole = None
        self._cles_section: dict[str, list] = {}
        self._boutons_section: dict[str, tuple] = {}    # cadenas, épingle, ↺
        self._verrous: set[str] = set()
        self._sans_effet: dict[tuple[str, str], str] = {}   # réglage grisé → raison
        self._aides: dict[tuple[str, str], str] = {}
        self._defauts: dict[tuple[str, str], object] = {}
        self._minuteur_sortie = QTimer(self)
        self._minuteur_sortie.setSingleShot(True)
        self._minuteur_sortie.setInterval(120)
        self._minuteur_sortie.timeout.connect(lambda: self._signaler(None))

        racine = QVBoxLayout(self)
        racine.setContentsMargins(4, 4, 4, 4)
        racine.setSpacing(4)
        self.filtre = QLineEdit()
        self.filtre.setPlaceholderText(tr("Rechercher un réglage, une notation (h_d,p) ou un repère (D-3)…"))
        self.filtre.setClearButtonEnabled(True)
        self.filtre.textChanged.connect(self._filtrer)
        racine.addWidget(self.filtre)

        self.onglets = QTabWidget()
        self.onglets.setDocumentMode(True)
        self.onglets.setUsesScrollButtons(True)
        racine.addWidget(self.onglets, 1)
        for i, (titre, infobulle, sections) in enumerate(ONGLETS):
            zone = QScrollArea()
            zone.setWidgetResizable(True)
            zone.setFrameShape(QScrollArea.NoFrame)
            zone.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            interieur = QWidget()
            lay = QVBoxLayout(interieur)
            lay.setContentsMargins(0, 2, 0, 0)
            lay.setSpacing(3)
            for titre_sec, ouverte, cles in sections:
                lay.addWidget(self._section(i, titre_sec, ouverte, cles))
            lay.addStretch(1)
            zone.setWidget(interieur)
            self.onglets.addTab(zone, tr(titre))
            self.onglets.setTabToolTip(i, tr(infobulle))
            self._titres_onglets.append(tr(titre))
            self._zones.append(zone)

    def _section(self, i_onglet, titre, ouverte, cles):
        c, tt = list(cles), tr(titre)
        cadenas = QToolButton()
        cadenas.setCheckable(True)
        cadenas.setIcon(icone_cadenas(False, COULEUR_ICONE))
        cadenas.setToolTip(tr("Verrouiller les réglages « {titre} »", titre=tt))
        cadenas.toggled.connect(lambda oui, t=titre: self.verrouiller(t, oui))
        epingle = QToolButton()
        epingle.setIcon(icone_epingle(COULEUR_ICONE))
        epingle.setPopupMode(QToolButton.MenuButtonPopup)
        epingle.clicked.connect(lambda _=False: self.defautModeleDemande.emit(c, tt))
        menu = QMenu(epingle)
        menu.addAction(tr("Définir comme défaut pour ce modèle"), lambda: self.defautModeleDemande.emit(c, tt))
        menu.addAction(tr("Remettre aux valeurs d'origine"), lambda: self.reglagesOrigine.emit(c, tt))
        menu.addAction(tr("Oublier le défaut de ce modèle"),
                                           lambda: self.defautModeleOublie.emit(c, tt))
        epingle.setMenu(menu)
        raz = QToolButton()
        raz.setText("↺")
        raz.clicked.connect(lambda _=False: self.reglagesReinitialises.emit(c, tt))
        sec = Section(tt, ouverte=ouverte, bouton=[cadenas, epingle, raz])
        self._cles_section[titre] = c
        self._boutons_section[titre] = (cadenas, epingle, raz, menu.actions()[2])
        form = QFormLayout(sec.contenu)
        form.setContentsMargins(6, 4, 4, 6)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(3)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)      # panneau étroit : curseur sous le libellé
        if titre == "Posture du corps":
            form.addRow(self._boutons_posture())
        for g, cle in cles:
            meta = P.definition(g, cle)
            if meta["type"] == "bool":
                w = Case(meta["libelle"], meta["defaut"])
                w.setToolTip(_aide(meta))
                form.addRow(w)
                lab = None
            else:
                w = Curseur(meta)
                w.glissement.connect(self.glissement)
                lab = etiquette(_libelle(meta), _aide(meta))
                w.setToolTip(_aide(meta))
                form.addRow(lab, w)
            w.valeurChangee.connect(lambda v, g=g, c=cle: self.valeurModifiee.emit(g, c, v))
            filtre = _Survol(self, (g, cle))
            for obj in (lab, w):
                if obj is not None:
                    obj.installEventFilter(filtre)
            self.widgets[(g, cle)] = w
            self._aides[(g, cle)] = _aide(meta)
            self.textes[(g, cle)] = (f"{meta['libelle']} {P.notation_texte(meta)} {meta.get('cote', '')} "
                                     f"{cle} {titre} {tr(titre)}").lower()
            self.lignes[(g, cle)] = (lab, w, form)
            self._place[(g, cle)] = (i_onglet, titre)
        if titre == "Cœur physique":
            form.addRow(self._boutons_calcul())
        self.sections[titre] = sec
        self._maj_boutons(titre)
        return sec

    def _boutons_posture(self):
        """Postures du corps : un clic règle les deux angles de la pesanteur."""
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self.boutons_posture = []
        for nom, incl, roulis in POSTURES:
            b = QPushButton(tr(nom))
            b.clicked.connect(lambda _=False, i=incl, r=roulis: self._poser(i, r))
            lay.addWidget(b)
            self.boutons_posture.append(b)
        return w

    def _poser(self, inclinaison, roulis):
        self.valeurModifiee.emit("posture", "gravite_inclinaison", inclinaison)
        self.valeurModifiee.emit("posture", "gravite_roulis", roulis)

    def _boutons_calcul(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self.btn_calculer = QPushButton(tr("Calculer (F5)"))
        self.btn_calculer.setToolTip(tr("Lance le calcul physique avec les réglages actuels. En attendant, "
                                        "la vue montre l'ancien modèle, plus rapide."))
        self.btn_calculer.clicked.connect(lambda _=False: self.calculDemande.emit())
        self.btn_comparer = QPushButton(tr("Avant / après (F6)"))
        self.btn_comparer.setToolTip(tr("Bascule entre l'ancien modèle et le cœur physique, sur les mêmes réglages."))
        self.btn_comparer.clicked.connect(lambda _=False: self.comparaisonDemandee.emit())
        lay.addWidget(self.btn_calculer)
        lay.addWidget(self.btn_comparer)
        return w

    def definir_sans_effet(self, raisons: dict):
        """Grise les réglages {(groupe, clé): raison} (sans effet pour l'instant) ; les autres
        retrouvent leur état, verrou de section compris."""
        if raisons == self._sans_effet:
            return
        touches = set(raisons) | set(self._sans_effet)
        self._sans_effet = dict(raisons)
        for k in touches:
            if k not in self.lignes:
                continue
            lab, w, _ = self.lignes[k]
            actif = k not in raisons and self._place[k][1] not in self._verrous
            aide = self._aides.get(k, "")
            if k in raisons:
                aide = (aide + "\n\n" if aide else "") + raisons[k]
            for x in (lab, w):
                if x is not None:
                    x.setEnabled(actif)
                    x.setToolTip(aide)

    # ------------------------------------------------------------------ verrous et défauts du modèle
    def verrouiller(self, titre, oui=True):
        """Bloque (ou débloque) tous les réglages d'une section."""
        oui = bool(oui)
        cadenas = self._boutons_section[titre][0]
        if cadenas.isChecked() != oui:
            cadenas.setChecked(oui)              # repasse par ici via `toggled`
            return
        if (titre in self._verrous) == oui:
            return
        (self._verrous.add if oui else self._verrous.discard)(titre)
        for k in self._cles_section[titre]:
            lab, w, _ = self.lignes[k]
            for x in (lab, w):
                if x is not None:
                    x.setEnabled(not oui and k not in self._sans_effet)
        self._maj_boutons(titre)
        self.verrouChange.emit(titre, oui)

    def verrous(self) -> list[str]:
        return sorted(self._verrous)

    def definir_verrous(self, titres):
        """Verrouille exactement ces sections (titres inconnus ignorés), sans autre effet."""
        voulus = {t for t in (titres or []) if t in self.sections}
        self.blockSignals(True)
        try:
            for t in self.sections:
                self.verrouiller(t, t in voulus)
        finally:
            self.blockSignals(False)

    def section_verrouillee(self, groupe, cle) -> bool:
        place = self._place.get((groupe, cle))
        return place is not None and place[1] in self._verrous

    def definir_defauts(self, defauts: dict):
        """Défauts propres au modèle {(groupe, clé): valeur} : cible de ↺ (sections et curseurs)."""
        self._defauts = dict(defauts or {})
        for k, w in self.widgets.items():
            if isinstance(w, Curseur):
                w.definir_defaut(self._defauts.get(k))
        for titre in self.sections:
            self._maj_boutons(titre)

    def _maj_boutons(self, titre):
        cadenas, epingle, raz, oublier = self._boutons_section[titre]
        tt = tr(titre)
        verrou = titre in self._verrous
        a_defaut = any(k in self._defauts for k in self._cles_section[titre])
        cadenas.setIcon(icone_cadenas(verrou, COULEUR_ACTIVE if verrou else COULEUR_ICONE))
        cadenas.setToolTip(tr("Déverrouiller les réglages « {titre} »", titre=tt) if verrou
                           else tr("Verrouiller les réglages « {titre} »", titre=tt))
        epingle.setIcon(icone_epingle(COULEUR_ACTIVE if a_defaut else COULEUR_ICONE))
        epingle.setToolTip(tr("Définir les valeurs actuelles de « {titre} » comme défaut pour ce modèle "
                              "(↺ y reviendra)", titre=tt)
                           + ("\n" + tr("Un défaut propre à ce modèle est défini.") if a_defaut else ""))
        oublier.setEnabled(a_defaut)
        raz.setToolTip(tr("Remettre « {titre} » au défaut de ce modèle", titre=tt) if a_defaut
                       else tr("Remettre les réglages « {titre} » à leurs valeurs par défaut", titre=tt))
        for b in (epingle, raz):
            b.setEnabled(not verrou)

    # ------------------------------------------------------------------ valeurs
    def definir(self, groupe, cle, valeur):
        self.widgets[(groupe, cle)].definir(valeur)

    def definir_tout(self, params: P.Parametres):
        for (g, c), w in self.widgets.items():
            w.definir(params.lire(g, c))

    # ------------------------------------------------------------------ survol et navigation
    def _entrer(self, cle):
        self._minuteur_sortie.stop()
        self._signaler(cle)

    def _sortir(self):
        self._minuteur_sortie.start()

    def _signaler(self, cle):
        if cle == self._survole:
            return
        self._survole = cle
        self.reglageSurvole.emit(*(cle or ("", "")))

    def montrer(self, groupe, cle):
        """Affiche le réglage : bon onglet, section ouverte, ligne visible et champ actif."""
        if (groupe, cle) not in self._place:
            return
        i, titre = self._place[(groupe, cle)]
        self.onglets.setCurrentIndex(i)
        sec = self.sections[titre]
        sec.entete.setChecked(True)
        w = self.widgets[(groupe, cle)]
        QTimer.singleShot(0, lambda: self._zones[i].ensureWidgetVisible(w, 10, 40))
        cible = getattr(w, "champ", w)
        cible.setFocus(Qt.OtherFocusReason)

    # ------------------------------------------------------------------ recherche
    def _filtrer(self, texte):
        t = texte.strip().lower()
        par_onglet = [0] * len(self._titres_onglets)
        par_section: dict[str, int] = {}
        for k, (lab, w, form) in self.lignes.items():
            ok = not t or t in self.textes[k]
            form.setRowVisible(w, ok)
            if ok:
                i, titre = self._place[k]
                par_onglet[i] += 1
                par_section[titre] = par_section.get(titre, 0) + 1
        for titre, sec in self.sections.items():
            touche = par_section.get(titre, 0) > 0
            sec.setVisible(touche or not t)
            if t and touche:
                sec.entete.setChecked(True)
        for i, titre in enumerate(self._titres_onglets):
            self.onglets.setTabText(i, f"{titre} ({par_onglet[i]})" if t else titre)
            self.onglets.setTabEnabled(i, not t or par_onglet[i] > 0)
        if t and par_onglet[self.onglets.currentIndex()] == 0:
            for i, n in enumerate(par_onglet):
                if n:
                    self.onglets.setCurrentIndex(i)
                    break
