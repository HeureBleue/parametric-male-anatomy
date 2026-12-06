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
from .organisation import FAMILLES, ONGLETS, POSTURES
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


def _esperluette(texte):
    """« & » affiché tel quel dans un titre d'onglet (sinon il souligne la lettre suivante)."""
    return texte.replace("&", "&&")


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
    pageChangee = Signal(object)                # page visible (onglet de famille ou page ajoutée)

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
        self.filtre.setObjectName("recherche")
        self.filtre.setPlaceholderText(tr("Rechercher un réglage, une notation (h_d,p) ou un repère (D-3)…"))
        self.filtre.setClearButtonEnabled(True)
        self.filtre.textChanged.connect(self._filtrer)

        # familles (Forme, Peau & physique, puis pages ajoutées : Apparence) → onglets → sections
        self.familles = QTabWidget()
        self.familles.setObjectName("familles")
        self.familles.setDocumentMode(True)
        racine.insertWidget(0, self.familles, 1)
        self._internes: list[QTabWidget] = []           # onglets de chaque famille de réglages
        self._titres_familles: list[str] = []
        self._pos_onglet: list[tuple[int, int]] = []    # onglet de ONGLETS → (famille, rang dans la famille)
        par_titre = {t: (t, info, secs) for t, info, secs in ONGLETS}
        rang_global = {t: i for i, (t, _, _) in enumerate(ONGLETS)}
        self._pos_onglet = [(0, 0)] * len(ONGLETS)
        self._zones = [None] * len(ONGLETS)
        self._titres_onglets = [tr(t) for t, _, _ in ONGLETS]
        for i_fam, (titre_fam, info_fam, titres) in enumerate(FAMILLES):
            page = QWidget()
            lay_page = QVBoxLayout(page)
            lay_page.setContentsMargins(0, 4, 0, 0)
            lay_page.setSpacing(4)
            interne = QTabWidget()
            interne.setObjectName("onglets_reglages")
            interne.setDocumentMode(True)
            interne.setUsesScrollButtons(True)
            interne.currentChanged.connect(lambda _i: self._page_changee())
            lay_page.addWidget(interne, 1)
            for titre in titres:
                i = rang_global[titre]
                _, infobulle, sections = par_titre[titre]
                zone = QScrollArea()
                zone.setWidgetResizable(True)
                zone.setFrameShape(QScrollArea.NoFrame)
                zone.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                interieur = QWidget()
                lay = QVBoxLayout(interieur)
                lay.setContentsMargins(0, 2, 0, 0)
                lay.setSpacing(5)
                for titre_sec, ouverte, cles in sections:
                    lay.addWidget(self._section(i, titre_sec, ouverte, cles))
                lay.addStretch(1)
                zone.setWidget(interieur)
                j = interne.addTab(zone, tr(titre))
                interne.setTabToolTip(j, tr(infobulle))
                self._pos_onglet[i] = (i_fam, j)
                self._zones[i] = zone
            self.familles.addTab(page, _esperluette(tr(titre_fam)))
            self.familles.setTabToolTip(i_fam, tr(info_fam))
            self._internes.append(interne)
            self._titres_familles.append(tr(titre_fam))
        self.familles.currentChanged.connect(self._famille_changee)
        self._famille_changee(0)

    # ------------------------------------------------------------------ familles et pages
    @property
    def onglets(self) -> QTabWidget:
        """Onglets de la famille affichée (la première si la page affichée n'en est pas une)."""
        i = self.familles.currentIndex()
        return self._internes[i if 0 <= i < len(self._internes) else 0]

    def _famille_changee(self, i):
        """La recherche suit la famille affichée ; elle n'a pas de sens sur les pages ajoutées."""
        if 0 <= i < len(self._internes):
            lay = self.familles.widget(i).layout()
            lay.insertWidget(0, self.filtre)
            self.filtre.show()
        else:
            self.filtre.hide()
        self._page_changee()

    def _page_changee(self):
        self.pageChangee.emit(self.page_courante())

    def page_courante(self):
        """Page visible : onglet de la famille affichée, ou page ajoutée (Apparence)."""
        i = self.familles.currentIndex()
        if 0 <= i < len(self._internes):
            return self._internes[i].currentWidget()
        return self.familles.currentWidget()

    def ajouter_onglet(self, famille, widget, titre, infobulle=""):
        """Ajoute un onglet libre (Couleurs de peau…) à une famille de réglages."""
        i_fam = [t for t, _, _ in FAMILLES].index(famille)
        interne = self._internes[i_fam]
        j = interne.addTab(widget, tr(titre))
        if infobulle:
            interne.setTabToolTip(j, tr(infobulle))

    def ajouter_famille(self, widget, titre, infobulle=""):
        """Ajoute une famille faite d'une seule page (Apparence)."""
        i = self.familles.addTab(widget, _esperluette(tr(titre)))
        if infobulle:
            self.familles.setTabToolTip(i, tr(infobulle))

    def montrer_page(self, widget):
        """Affiche une page ajoutée : famille, puis onglet."""
        for i_fam, interne in enumerate(self._internes):
            j = interne.indexOf(widget)
            if j >= 0:
                self.familles.setCurrentIndex(i_fam)
                interne.setCurrentIndex(j)
                return
        i = self.familles.indexOf(widget)
        if i >= 0:
            self.familles.setCurrentIndex(i)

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
        i_fam, j = self._pos_onglet[i]
        self.familles.setCurrentIndex(i_fam)
        self._internes[i_fam].setCurrentIndex(j)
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
        par_famille = [0] * len(self._internes)
        for i, titre in enumerate(self._titres_onglets):
            i_fam, j = self._pos_onglet[i]
            par_famille[i_fam] += par_onglet[i]
            interne = self._internes[i_fam]
            interne.setTabText(j, f"{titre} ({par_onglet[i]})" if t else titre)
            interne.setTabEnabled(j, not t or par_onglet[i] > 0)
        for i_fam, titre in enumerate(self._titres_familles):
            self.familles.setTabText(i_fam, _esperluette(f"{titre} ({par_famille[i_fam]})" if t else titre))
        if not t:
            return
        # la famille, puis l'onglet affichés montrent au moins un résultat
        i_fam = self.familles.currentIndex()
        if i_fam < len(self._internes) and par_famille[i_fam] == 0:
            for k, n in enumerate(par_famille):
                if n:
                    self.familles.setCurrentIndex(k)    # déplace aussi le champ de recherche
                    self.filtre.setFocus(Qt.OtherFocusReason)
                    break
        i_fam = self.familles.currentIndex()
        if i_fam >= len(self._internes):
            return
        interne = self._internes[i_fam]
        rangs = {j: i for i, (f, j) in enumerate(self._pos_onglet) if f == i_fam}
        courant = interne.currentIndex()
        if courant not in rangs or par_onglet[rangs[courant]] == 0:
            for j, i in sorted(rangs.items()):
                if par_onglet[i]:
                    interne.setCurrentIndex(j)
                    break
