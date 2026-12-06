"""Panneau des réglages de rendu : affichage, matériau, éclairage, image de référence, caméra.

Ces réglages ne modifient pas la géométrie : ils sont transmis directement à la `Scene`.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGridLayout, QHeaderView, QLabel, QMessageBox,
                               QPushButton, QScrollArea, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                               QWidget)

from .. import comparaison as CP
from ..i18n import nombre, tr
from ..rendu.scene import MATERIAUX
from .widgets import BoutonCouleur, Case, Curseur

IMAGES = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"   # filtre ; traduit à l'usage


def _curseur(mini, maxi, pas, defaut, unite=""):
    return Curseur({"type": "int" if isinstance(pas, int) and isinstance(defaut, int) else "float",
                    "mini": mini, "maxi": maxi, "pas": pas, "unite": unite, "defaut": defaut})


def _combo(choix, courant):
    """Liste déroulante : texte affiché traduit, valeur interne (française) dans les données."""
    c = QComboBox()
    for v in choix:
        c.addItem(tr(v), v)
    c.setCurrentIndex(max(0, c.findData(courant)))
    return c


# mots des noms de palettes (dossiers de textures/…/carnations) → texte affiché, traduit
_MOTS_CARNATION = {"ivoire": "ivoire", "clair": "clair", "miel": "miel", "beige": "beige",
                   "ambre": "ambre", "brun": "brun", "moyen": "moyen", "fonce": "foncé",
                   "profond": "profond", "ebene": "ébène", "neutre": "neutre", "rose": "rosé",
                   "dore": "doré", "olive": "olive"}


def _nom_carnation(nom):
    """« 06_clair_rose » → « 06 · clair rosé » (mots traduits) ; "" → « Couleurs libres »."""
    if not nom:
        return tr("Couleurs libres")
    num, _, reste = nom.partition("_")
    return f"{num} · " + " ".join(tr(_MOTS_CARNATION.get(m, m)) for m in reste.split("_"))


def _aide(texte):
    lab = QLabel(texte)
    lab.setWordWrap(True)
    lab.setObjectName("aide")              # style : apparence.feuille_de_style
    return lab


class PanneauRendu(QTabWidget):
    reglageScene = Signal()   # émis quand un réglage de scène change (fichier « modifié »)

    def __init__(self, scene, parent=None):
        super().__init__(parent)
        self.setObjectName("onglets_reglages")       # onglets en pastilles, comme les réglages
        self.setDocumentMode(True)
        self.setUsesScrollButtons(True)
        self.scene = scene
        self.dossier_images = str(Path.home())
        self.addTab(self._onglet_affichage(), tr("Affichage"))
        self.addTab(self._onglet_materiau(), tr("Matériau"))
        # couleurs de peau : construites ici (même matériau), affichées par la fenêtre dans
        # « Peau & physique »
        from .panneau_couleurs import PanneauCouleurs
        self.panneau_couleurs = PanneauCouleurs(scene)
        self.panneau_couleurs.reglageScene.connect(self.reglageScene)
        self.panneau_couleurs.couleursBaseChangees.connect(self.synchroniser)
        self.addTab(self._onglet_eclairage(), tr("Éclairage"))
        self.addTab(self._onglet_reference(), tr("Référence"))
        self.addTab(self._onglet_camera(), tr("Caméra"))
        self.addTab(self._onglet_comparaison(), tr("Comparer"))
        self._mesures = {}

    # ------------------------------------------------------------------ outils
    @staticmethod
    def _page():
        zone = QScrollArea()
        zone.setWidgetResizable(True)
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(8, 8, 8, 8)
        form.setVerticalSpacing(5)
        zone.setWidget(w)
        return zone, form

    def _lier(self, widget, fonction, cle):
        def rappel(v):
            fonction(**{cle: v})
            self.reglageScene.emit()
        if isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(lambda _i, w=widget: rappel(w.currentData()))
        elif isinstance(widget, BoutonCouleur):
            widget.couleurChangee.connect(rappel)
        else:
            widget.valeurChangee.connect(rappel)
        return widget

    # ------------------------------------------------------------------ onglets
    def _onglet_affichage(self):
        zone, f = self._page()
        a, s = self.scene.affichage, self.scene
        self.w_aff = {}
        ap = s.appliquer_affichage
        self.w_aff["mode"] = self._lier(_combo(["Surface", "Surface + arêtes", "Fil de fer", "Points"], a.mode),
                                        ap, "mode")
        f.addRow(tr("Représentation"), self.w_aff["mode"])
        self.w_aff["couleurs"] = self._lier(
            _combo(["Matériau", "Régions", "Courbure moyenne", "Normales"], a.couleurs), ap, "couleurs")
        f.addRow(tr("Couleurs"), self.w_aff["couleurs"])
        self.w_aff["couleur_aretes"] = self._lier(BoutonCouleur(a.couleur_aretes), ap, "couleur_aretes")
        f.addRow(tr("Couleur des arêtes"), self.w_aff["couleur_aretes"])
        for cle, texte in [("lisse", "Ombrage lissé"), ("isolignes", "Lignes de sections et méridiens"),
                           ("silhouette", "Contour (silhouette)"), ("axe", "Axe longitudinal"),
                           ("schema", "Plans de référence et constructions du schéma"),
                           ("repere", "Repère d'orientation"), ("grille", "Grille graduée (cm)"),
                           ("regle", "Règle de 10 cm"),
                           ("mesure", "Règle de mesure posée sur le dos"),
                           ("anatomie", "Anatomie interne (corps caverneux, spongieux, urètre…)"),
                           ("coupe_sagittale", "Coupe sagittale (face coupée vue de côté)")]:
            self.w_aff[cle] = self._lier(Case(tr(texte), getattr(a, cle)), ap, cle)
            f.addRow(self.w_aff[cle])
        self.w_aff["anatomie"].setToolTip(tr(
            "Organes internes déduits de la forme en érection (voir docs/anatomie_physique.md). "
            "Sans coupe, la peau devient translucide ; avec une coupe, les faces coupées sont pleines."))
        self.w_aff["coupe_decalage"] = self._lier(_curseur(-3.0, 3.0, 0.05, a.coupe_decalage, "cm"), ap,
                                                  "coupe_decalage")
        self.w_aff["coupe_decalage"].setToolTip(tr("0 : plan médian (cloison, urètre) ; −0,6 environ : à travers "
                                                   "le corps caverneux droit"))
        f.addRow(tr("Plan sagittal décalé de"), self.w_aff["coupe_decalage"])
        self.w_aff["coupe_transversale"] = self._lier(Case(tr("Coupe transversale (vue depuis la pointe)"),
                                                           a.coupe_transversale), ap, "coupe_transversale")
        f.addRow(self.w_aff["coupe_transversale"])
        self.w_aff["coupe_position"] = self._lier(_curseur(0.0, 100.0, 1.0, a.coupe_position, "%"), ap,
                                                  "coupe_position")
        self.w_aff["coupe_position"].setToolTip(tr("Position du plan le long de l'axe : 0 % au pubis, 100 % à la pointe"))
        f.addRow(tr("Position de la coupe"), self.w_aff["coupe_position"])
        carre = "<span style='color:{}'>■</span> {}"
        leg_anat = _aide(tr("Anatomie :") + " " + " · ".join(
            carre.format(c, tr(t)) for c, t in (("#f3efe6", "albuginée"), ("#8e2328", "corps caverneux"),
                                                ("#c75a63", "spongieux, gland"), ("#f2c4bc", "urètre"),
                                                ("#e6d8bc", "fascia de Buck"), ("#3d5394", "veine"),
                                                ("#d23a2c", "artères"))))
        f.addRow(leg_anat)
        self.w_aff["pas_sections"] = self._lier(_curseur(1, 40, 1, a.pas_sections), ap, "pas_sections")
        f.addRow(tr("Une section sur"), self.w_aff["pas_sections"])
        self.w_aff["pas_meridiens"] = self._lier(_curseur(1, 64, 1, a.pas_meridiens), ap, "pas_meridiens")
        f.addRow(tr("Un méridien sur"), self.w_aff["pas_meridiens"])
        self.w_aff["epaisseur_traits"] = self._lier(_curseur(0.5, 6.0, 0.5, a.epaisseur_traits), ap,
                                                    "epaisseur_traits")
        f.addRow(tr("Épaisseur des traits"), self.w_aff["epaisseur_traits"])
        f.addRow(_aide(tr("Régions : socle · raccord · tige · sillon · couronne · gland · méat · prépuce · scrotum")))
        return zone

    def _onglet_materiau(self):
        zone, f = self._page()
        m = self.scene.materiau
        am = self._appliquer_materiau
        self.w_mat = {}
        self.w_mat["prereglage"] = self._lier(_combo(list(MATERIAUX), m.prereglage), am, "prereglage")
        f.addRow(tr("Préréglage"), self.w_mat["prereglage"])
        from ..rendu import peau
        c = QComboBox()
        for v in [""] + sorted(peau.palettes()):
            c.addItem(_nom_carnation(v), v)
        c.setCurrentIndex(max(0, c.findData(m.carnation)))
        c.setToolTip(tr("Palette de la bibliothèque de textures : fixe les couleurs de la peau, du "
                        "gland et du sac, et le grain de couleur des textures de peau."))
        self.w_mat["carnation"] = self._lier(c, am, "carnation")
        f.addRow(tr("Carnation"), self.w_mat["carnation"])
        for cle, texte in [("peau", "Peau"), ("gland", "Gland"), ("scrotum", "Scrotum")]:
            self.w_mat[cle] = self._lier(BoutonCouleur(getattr(m, cle)), am, cle)
            f.addRow(tr(texte), self.w_mat[cle])
        for cle, texte, mini, maxi, pas in [("teinte_gland", "Teinte du gland", 0, 1, 0.01),
                                            ("ambiante", "Lumière ambiante", 0, 1, 0.01),
                                            ("diffuse", "Diffuse", 0, 1, 0.01),
                                            ("speculaire", "Spéculaire", 0, 1, 0.01),
                                            ("brillance", "Brillance", 1, 100, 1.0),
                                            ("opacite", "Opacité", 0.05, 1, 0.01)]:
            self.w_mat[cle] = self._lier(_curseur(mini, maxi, pas, getattr(m, cle)), am, cle)
            f.addRow(tr(texte), self.w_mat[cle])
        for cle, texte in [("variation", "Variations de pigmentation"),
                           ("teinte_veines", "Veines vues par transparence")]:
            self.w_mat[cle] = self._lier(_curseur(0, 1, 0.01, getattr(m, cle)), am, cle)
            f.addRow(tr(texte), self.w_mat[cle])
        self.w_mat["rendu_peau"] = self._lier(
            Case(tr("Éclairage de peau (diffusion, Fresnel, pores)"), m.rendu_peau), am, "rendu_peau")
        self.w_mat["rendu_peau"].setToolTip(tr(
            "Diffusion sous-cutanée approchée, reflets de Fresnel et micro-relief procédural.\n"
            "Actif en mode Surface avec les couleurs « Matériau » et sans PBR."))
        f.addRow(self.w_mat["rendu_peau"])
        for cle, texte in [("diffusion", "Peau : diffusion sous-cutanée"),
                           ("veloute", "Peau : velouté"),
                           ("micro_relief", "Peau : pores et ridules"),
                           ("humidite", "Muqueuses : reflet humide"),
                           ("occlusion", "Creux et plis assombris")]:
            self.w_mat[cle] = self._lier(_curseur(0, 1, 0.01, getattr(m, cle)), am, cle)
            f.addRow(tr(texte), self.w_mat[cle])
        self.w_mat["textures"] = self._lier(Case(tr("Textures de peau"), m.textures), am, "textures")
        self.w_mat["textures"].setToolTip(tr(
            "Grain de peau tiré d'images (couleur, rugosité, relief), collé à la peau : il suit le "
            "prépuce quand il glisse.\nDemande l'éclairage de peau."))
        f.addRow(self.w_mat["textures"])
        for cle, texte, mini, maxi in [("texture_couleur", "Textures : grain de couleur", 0, 1),
                                       ("texture_rugosite", "Textures : rugosité", 0, 1),
                                       ("texture_relief", "Textures : relief", 0, 2),
                                       ("texture_echelle", "Textures : taille du grain", 0.25, 4)]:
            self.w_mat[cle] = self._lier(_curseur(mini, maxi, 0.01, getattr(m, cle)), am, cle)
            f.addRow(tr(texte), self.w_mat[cle])
        self.w_mat["pbr"] = self._lier(Case(tr("Rendu physique (PBR)"), m.pbr), am, "pbr")
        f.addRow(self.w_mat["pbr"])
        self.w_mat["metal"] = self._lier(_curseur(0, 1, 0.01, m.metal), am, "metal")
        f.addRow(tr("PBR : métal"), self.w_mat["metal"])
        self.w_mat["rugosite"] = self._lier(_curseur(0, 1, 0.01, m.rugosite), am, "rugosite")
        f.addRow(tr("PBR : rugosité"), self.w_mat["rugosite"])
        return zone

    def _appliquer_materiau(self, **changes):
        self.scene.appliquer_materiau(**changes)
        if "prereglage" in changes:
            self.synchroniser()
        elif {"peau", "gland", "scrotum", "teinte_gland", "carnation"} & set(changes):
            for cle in ("peau", "gland", "scrotum"):
                self.w_mat[cle].definir(getattr(self.scene.materiau, cle))
            self.panneau_couleurs.synchroniser()

    def quitter_couleurs(self):
        """Hors de l'onglet Couleurs de peau, plus de fausses couleurs ni de zone surlignée."""
        if self.scene.zones_visibles or self.scene.zone_survolee:
            self.scene.montrer_zones(visibles=False, survol=None)
            self.panneau_couleurs.case_zones.definir(False)

    def _onglet_eclairage(self):
        zone, f = self._page()
        e = self.scene.eclairage
        ae = self.scene.appliquer_eclairage
        self.w_ecl = {}
        self.w_ecl["prereglage"] = self._lier(
            _combo(["Studio", "Face", "Rasante", "Contre-jour", "Kit VTK"], e.prereglage), ae, "prereglage")
        f.addRow(tr("Préréglage"), self.w_ecl["prereglage"])
        self.w_ecl["intensite"] = self._lier(_curseur(0.1, 2.5, 0.05, e.intensite), ae, "intensite")
        f.addRow(tr("Intensité"), self.w_ecl["intensite"])
        self.w_ecl["azimut"] = self._lier(_curseur(-180, 180, 1.0, e.azimut, "°"), ae, "azimut")
        f.addRow(tr("Azimut (principale)"), self.w_ecl["azimut"])
        self.w_ecl["elevation"] = self._lier(_curseur(-80, 80, 1.0, e.elevation, "°"), ae, "elevation")
        f.addRow(tr("Élévation (principale)"), self.w_ecl["elevation"])
        self.w_ecl["occlusion"] = self._lier(Case(tr("Occlusion ambiante (SSAO)"), e.occlusion), ae, "occlusion")
        f.addRow(self.w_ecl["occlusion"])
        self.w_ecl["fond_haut"] = self._lier(BoutonCouleur(e.fond_haut), ae, "fond_haut")
        f.addRow(tr("Fond (haut)"), self.w_ecl["fond_haut"])
        self.w_ecl["fond_bas"] = self._lier(BoutonCouleur(e.fond_bas), ae, "fond_bas")
        f.addRow(tr("Fond (bas)"), self.w_ecl["fond_bas"])
        f.addRow(_aide(tr("Les lumières suivent la caméra. « Rasante » fait ressortir le relief de surface.")))
        return zone

    def _onglet_reference(self):
        zone, f = self._page()
        r = self.scene.reference
        ar = self._appliquer_reference
        self.w_ref = {}
        bouton = QPushButton(tr("Importer une image…"))
        bouton.clicked.connect(self.importer_image)
        retirer = QPushButton(tr("Retirer"))
        retirer.clicked.connect(lambda: self._appliquer_reference(chemin=""))
        f.addRow(bouton, retirer)
        self.lab_ref = QLabel(Path(r.chemin).name if r.chemin else tr("Aucune image"))
        self.lab_ref.setWordWrap(True)
        f.addRow(self.lab_ref)
        self.w_ref["visible"] = self._lier(Case(tr("Visible"), r.visible), ar, "visible")
        f.addRow(self.w_ref["visible"])
        self.w_ref["mode"] = self._lier(_combo(["Plan 3D", "Arrière-plan"], r.mode), ar, "mode")
        f.addRow(tr("Mode"), self.w_ref["mode"])
        self.w_ref["orientation"] = self._lier(_combo(["Profil", "Face", "Dessus"], r.orientation), ar,
                                               "orientation")
        f.addRow(tr("Plan"), self.w_ref["orientation"])
        for cle, texte, mini, maxi, pas, unite in [("largeur", "Largeur", 2, 120, 0.5, "cm"),
                                                   ("decalage_h", "Décalage horizontal", -60, 60, 0.1, "cm"),
                                                   ("decalage_v", "Décalage vertical", -60, 60, 0.1, "cm"),
                                                   ("profondeur", "Distance derrière", -40, 60, 0.5, "cm"),
                                                   ("rotation", "Rotation", -180, 180, 0.5, "°"),
                                                   ("opacite", "Opacité", 0.05, 1, 0.01, "")]:
            self.w_ref[cle] = self._lier(_curseur(mini, maxi, pas, getattr(r, cle), unite), ar, cle)
            f.addRow(tr(texte), self.w_ref[cle])
        self.w_ref["miroir"] = self._lier(Case(tr("Miroir horizontal"), r.miroir), ar, "miroir")
        f.addRow(self.w_ref["miroir"])
        f.addRow(_aide(tr("« Plan 3D » place l'image dans la scène (profil : vue de droite, la pointe vers la "
                          "droite de l'image). « Arrière-plan » la fixe derrière la vue, quelle que soit la caméra : "
                          "pratique pour caler le modèle sur une photo.")))
        return zone

    def _appliquer_reference(self, **changes):
        try:
            self.scene.appliquer_reference(**changes)
        except Exception as exc:  # image illisible, etc.
            QMessageBox.warning(self, tr("Image de référence"), tr("Impossible d'afficher l'image :") + f"\n{exc}")
            self.scene.reference.chemin = ""
        r = self.scene.reference
        self.lab_ref.setText(Path(r.chemin).name if r.chemin else tr("Aucune image"))

    def importer_image(self):
        chemin, _ = QFileDialog.getOpenFileName(self, tr("Image de référence"), self.dossier_images, tr(IMAGES))
        if chemin:
            self.dossier_images = str(Path(chemin).parent)
            self._appliquer_reference(chemin=chemin, visible=True)
            self.w_ref["visible"].definir(True)
            self.reglageScene.emit()

    def _onglet_camera(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        grille = QGridLayout()
        vues = [("Face", "face"), ("Trois-quarts", "trois_quarts"), ("Profil droit", "profil_droit"),
                ("Profil gauche", "profil_gauche"), ("Dessus", "dessus"), ("Dessous", "dessous")]
        for k, (texte, nom) in enumerate(vues):
            b = QPushButton(tr(texte))
            b.clicked.connect(lambda _=False, n=nom: self.scene.vue(n))
            grille.addWidget(b, k // 2, k % 2)
        lay.addLayout(grille)
        form = QFormLayout()
        self.w_par = Case(tr("Projection orthographique"), False)
        self.w_par.valeurChangee.connect(self.scene.projection_parallele)
        form.addRow(self.w_par)
        self.w_angle = _curseur(5, 90, 1.0, 30.0, "°")
        self.w_angle.valeurChangee.connect(self._angle)
        form.addRow(tr("Angle de vue"), self.w_angle)
        lay.addLayout(form)
        lay.addWidget(_aide(tr("Souris : clic gauche = rotation, Maj + clic ou clic du milieu = déplacement, "
                               "molette ou clic droit = zoom. Touche R : recadrer.")))
        lay.addStretch(1)
        return w

    def _onglet_comparaison(self):
        """Objet posé à côté du modèle et rapports de taille avec des repères familiers."""
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        a = self.scene.affichage
        ap = self.scene.appliquer_affichage
        c = QComboBox()
        c.addItem(tr("Aucun"), "")
        for cle, o in CP.OBJETS.items():
            c.addItem(tr(o.nom), cle)
        c.setCurrentIndex(max(0, c.findData(a.objet)))
        self.w_aff["objet"] = self._lier(c, ap, "objet")
        c.currentIndexChanged.connect(lambda _i: self._maj_comparaison())
        f.addRow(tr("Objet à côté du modèle"), c)
        p = QComboBox()
        p.addItem(tr("Couché à côté de la verge"), "le_long")
        p.addItem(tr("Debout sur le sol"), "debout")
        p.setCurrentIndex(max(0, p.findData(a.objet_pose)))
        self.w_aff["objet_pose"] = self._lier(p, ap, "objet_pose")
        f.addRow(tr("Position"), p)
        lay.addLayout(f)
        self.arbre_comparaison = QTreeWidget()
        self.arbre_comparaison.setColumnCount(2)
        self.arbre_comparaison.setHeaderLabels([tr("Rapport"), tr("Repère")])
        self.arbre_comparaison.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.arbre_comparaison.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.arbre_comparaison.setRootIsDecorated(True)
        lay.addWidget(self.arbre_comparaison, 1)
        lay.addWidget(_aide(tr("Rapport = mesure du modèle ÷ mesure du repère (1 = même taille). Les repères "
                               "sont des moyennes d'adultes et des formats courants, arrondis : un ordre de "
                               "grandeur, pas une mesure précise.")))
        return w

    def definir_mesures(self, mesures):
        """Mesures du modèle affiché (appelé à chaque reconstruction)."""
        self._mesures = dict(mesures)
        self._maj_comparaison()

    def _maj_comparaison(self):
        arbre = getattr(self, "arbre_comparaison", None)
        if arbre is None:
            return
        arbre.clear()
        valeurs = CP.valeurs_modele(self._mesures)
        gras = QFont(arbre.font())
        gras.setBold(True)

        def ligne(parent, rapport, texte):
            it = QTreeWidgetItem(parent, [f"{nombre(rapport, 2)} ×", texte])
            it.setTextAlignment(0, Qt.AlignRight | Qt.AlignVCenter)
            return it

        def unite(g):
            return CP.GRANDEURS[g][2]

        cle = self.scene.affichage.objet
        if cle in CP.OBJETS:
            o = CP.OBJETS[cle]
            haut = QTreeWidgetItem(arbre, ["", tr("Comparé à : {nom}", nom=tr(o.nom))])
            haut.setFont(1, gras)
            for g, vm, vo, r in CP.rapports_objet(self._mesures, cle):
                it = ligne(haut, r, tr("{grandeur} : {modele} {u} pour {objet} {u}", grandeur=tr(CP.GRANDEURS[g][0]),
                                       modele=nombre(vm), objet=nombre(vo), u=unite(g)))
                it.setFont(0, gras)
            haut.setExpanded(True)
        for g, lignes in CP.rapports_reperes(self._mesures).items():
            titre, _, u = CP.GRANDEURS[g]
            haut = QTreeWidgetItem(arbre, ["", f"{tr(titre)} : {nombre(valeurs[g])} {u}"])
            haut.setFont(1, gras)
            for rep, r in lignes:
                ligne(haut, r, f"{tr(rep.nom)} ({nombre(rep.valeur, 1)} {u})")
            haut.setExpanded(True)

    def _angle(self, v):
        self.scene.pl.camera.view_angle = float(v)
        self.scene.pl.render()

    # ------------------------------------------------------------------ synchronisation
    def synchroniser(self):
        """Recopie l'état de la scène dans les contrôles (après chargement d'un fichier)."""
        s = self.scene
        for groupe, objet in ((self.w_aff, s.affichage), (self.w_mat, s.materiau), (self.w_ecl, s.eclairage),
                              (self.w_ref, s.reference)):
            for cle, w in groupe.items():
                v = getattr(objet, cle)
                if isinstance(w, QComboBox):
                    w.blockSignals(True)
                    i = w.findData(v)
                    if i < 0:                  # valeur inconnue (ancien fichier) : montrée telle quelle
                        w.addItem(tr(v), v)
                        i = w.count() - 1
                    w.setCurrentIndex(i)
                    w.blockSignals(False)
                else:
                    w.definir(v)
        self.lab_ref.setText(Path(s.reference.chemin).name if s.reference.chemin else tr("Aucune image"))
        self.w_par.definir(bool(s.pl.camera.parallel_projection))
        self.w_angle.definir(float(s.pl.camera.view_angle))
        self._maj_comparaison()
        self.panneau_couleurs.synchroniser()
