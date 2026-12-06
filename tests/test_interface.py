"""Essai de bout en bout de l'interface : fenêtre réelle, réglages en rafale, annulation,
affichages, fichiers. Lancer : python -m pytest tests/test_interface.py (une fenêtre s'ouvre
brièvement)."""
import os
import random
import time

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from modeleur import parametres as P
from modeleur.i18n import tr
from modeleur.fichiers import parametres_json


@pytest.fixture(scope="module")
def fenetre(tmp_path_factory):
    app = QApplication.instance() or QApplication([])
    from modeleur.interface.fenetre import FenetrePrincipale
    d = tmp_path_factory.mktemp("ui")
    f = FenetrePrincipale(confirmer_fermeture=False, fichier_reglages=d / "config.ini")
    f.show()
    app.processEvents()
    yield f, app, d
    f.close()
    app.processEvents()


def attendre(app, f):
    """Jusqu'à ce que le modèle affiché corresponde aux réglages (calcul en arrière-plan)."""
    app.processEvents()
    f.attendre_modele()
    app.processEvents()


def test_reglages_en_rafale(fenetre):
    f, app, _ = fenetre
    rng = random.Random(3)
    cles = [(g, m["nom"], m) for g in P.GROUPES for m in P.definitions(g) if g != "maillage"]
    t0 = time.perf_counter()
    n = 0
    for _ in range(120):
        g, c, m = rng.choice(cles)
        if m["type"] == "bool":
            v = not f.params.lire(g, c)
        elif m["type"] == "int":
            v = rng.randint(m["mini"], min(m["maxi"], m["mini"] + 20))
        else:
            v = rng.uniform(m["mini"], m["maxi"])
        f.panneau.widgets[(g, c)].definir(v)
        f._sur_valeur(g, c, P.convertir(v, m))
        attendre(app, f)
        n += 1
    dt = (time.perf_counter() - t0) / n
    assert f.modele is not None
    assert tr("Erreur de construction : {exc} (dernier modèle conservé)", exc="")[:6] not in f.lab_alerte.text()
    print(f"\n{n} changements, {dt * 1000:.0f} ms par changement (géométrie + affichage)")


def test_annuler_retablir(fenetre):
    f, app, _ = fenetre
    f.appliquer_jeu(P.Parametres())
    f.pile.clear()
    f._sur_valeur("axe", "longueur_proximale", 6.0)
    f._sur_valeur("axe", "longueur_proximale", 6.5)     # fusionné avec le précédent
    f._sur_valeur("gland", "longueur", 4.0)
    attendre(app, f)
    assert f.pile.count() == 2
    f.pile.undo(); f.pile.undo()
    attendre(app, f)
    assert f.params.axe.longueur_proximale == P.AxeLongitudinal().longueur_proximale
    assert f.panneau.widgets[("axe", "longueur_proximale")].valeur() == pytest.approx(
        P.AxeLongitudinal().longueur_proximale)
    f.pile.redo()
    attendre(app, f)
    assert f.params.axe.longueur_proximale == 6.5


def test_affichages(fenetre):
    f, app, _ = fenetre
    sc = f.scene
    for couleurs in ["Régions", "Courbure moyenne", "Normales", "Matériau"]:
        sc.appliquer_affichage(couleurs=couleurs)
    for mode in ["Surface + arêtes", "Fil de fer", "Points", "Surface"]:
        sc.appliquer_affichage(mode=mode)
    sc.appliquer_affichage(isolignes=True, silhouette=True, axe=True, schema=True, grille=True, regle=True,
                           coupe_sagittale=True)
    f._sur_valeur("axe", "flexion_distale", 25.0)
    attendre(app, f)
    sc.appliquer_affichage(isolignes=False, silhouette=False, axe=False, schema=False, grille=False, regle=False,
                           coupe_sagittale=False)
    for pre in ["Studio", "Face", "Rasante", "Contre-jour", "Kit VTK", "Studio"]:
        sc.appliquer_eclairage(prereglage=pre)
    sc.appliquer_eclairage(occlusion=True)
    sc.appliquer_eclairage(occlusion=False)
    for pre in ["Peau PBR", "Plâtre (référence)", "Peau claire"]:
        sc.appliquer_materiau(prereglage=pre)
    for v in ["face", "profil_droit", "dessus", "trois_quarts"]:
        sc.vue(v)
    app.processEvents()


def test_glissement_apercu(fenetre):
    f, app, _ = fenetre
    f._derniere_duree = 100.0
    f._sur_glissement(True)
    for v in (10, 11, 12, 13):
        f._sur_valeur("axe", "longueur_proximale", float(v) / 2)
        attendre(app, f)
    assert f.modele.pieces["verge"].grille[1] == f.params.maillage.resolution_angulaire // 2
    f._sur_glissement(False)
    attendre(app, f)
    assert f.modele.pieces["verge"].grille[1] == f.params.maillage.resolution_angulaire


def test_fichiers(fenetre):
    f, app, d = fenetre
    f.chemin = d / "essai.json"
    assert f.enregistrer()
    p, etat, rq = parametres_json.charger(d / "essai.json")
    assert p.vers_dict() == f.params.vers_dict()
    assert "camera" in etat
    f.ouvrir(d / "essai.json")
    attendre(app, f)
    from modeleur.interface.fenetre import exporter_vues
    ecrits = exporter_vues(f.modele, f.scene, {"vues": ["courante", "profil_droit"], "taille": (512, 512),
                                               "rendu": True, "transparent": True, "profondeur": True,
                                               "normales": True, "masque": True, "dossier": str(d),
                                               "prefixe": "essai"})
    assert len(ecrits) == 10 and all(e.exists() for e in ecrits)
    f.vue3d.screenshot(str(d / "fenetre.png"))


def test_endurance_memoire(fenetre):
    """300 modifications, dont des changements de résolution (acteurs recréés) : la mémoire reste stable."""
    from tests.memoire import memoire_privee_mo, tas_pilote_opengl_mo
    f, app, _ = fenetre
    rng = random.Random(9)

    def glisser(n):
        # comme un utilisateur qui fait glisser les curseurs : aperçus allégés, puis une
        # reconstruction complète à chaque relâchement (tous les 25 tours)
        try:
            for i in range(n):
                if i % 25 == 0:
                    f._sur_glissement(False)
                    f._sur_valeur("maillage", "resolution_angulaire", rng.choice([64, 96, 128]))
                    attendre(app, f)
                    f._sur_glissement(True)
                f._sur_valeur("axe", "flexion_proximale", rng.uniform(-60, 40))
                f._sur_valeur("prepuce", "couverture", rng.uniform(0, 1))
                attendre(app, f)
        finally:
            f._sur_glissement(False)
            attendre(app, f)

    def sans_caches():
        # les caches de calcul sont bornés par construction (120 + 60 Mo) : on mesure les fuites
        import gc
        from modeleur.geometrie import peau_unique, scrotum
        peau_unique._CACHE.clear()
        scrotum._CACHE.clear()
        gc.collect()
        return memoire_privee_mo()
    # mise en route (tas, VTK, Numba) : sa taille varie d'une exécution à l'autre, ce n'est pas
    # une fuite ; on mesure ensuite la pente
    glisser(100)
    avant = sans_caches()
    glisser(300)
    apres = sans_caches()
    # mémoire privée, sans le tas du pilote OpenGL : il grossit selon la charge de la carte
    # graphique, pas selon le programme (voir tests/memoire.py)
    print(f"\nInterface : mémoire {avant:.0f} -> {apres:.0f} Mo après 300 modifications "
          f"(tas du pilote OpenGL, non compté : {tas_pilote_opengl_mo():.0f} Mo)")
    assert apres - avant < 150


def test_barre_des_vues(fenetre):
    """Panneaux Vue et Afficher posés sur la vue 3D (bord droit) : boutons de vue, bascule du
    scrotum (annulable) et règle de mesure."""
    f, app, _ = fenetre
    _, vue, afficher = f.superpositions.panneaux   # ★, Vue, Afficher
    assert (vue.titre.text(), afficher.titre.text()) == (tr("Vue"), tr("Afficher"))
    boutons = vue.boutons + afficher.boutons
    textes = [b.text() for b in boutons]
    for t in ("Face", "3/4", "Côté", "Dessus", "Dessous", "Scrotum", "Règle", "Anatomie", "Coupe"):
        assert tr(t) in textes
    # collés au bord droit de la vue, au-dessus d'elle
    assert f.superpositions.geometry().right() <= f.vue3d.width()
    assert f.superpositions.x() > f.vue3d.width() // 2
    cam = f.scene.pl.camera
    for b in vue.boutons:
        if b.text() in (tr("Côté"), tr("Dessus")):
            a = b.defaultAction()
            a.trigger()
            app.processEvents()
            d = np.subtract(cam.position, cam.focal_point)
            d = d / np.linalg.norm(d)
            attendu = {tr("Côté"): (-1, 0, 0), tr("Dessus"): (0, 1, 0.15)}[a.text()]
            assert np.dot(d, attendu / np.linalg.norm(attendu)) > 0.99
    present = f.params.scrotum.present
    f.act_scrotum.trigger()
    attendre(app, f)
    assert f.params.scrotum.present != present
    assert ("scrotum" in f.modele.pieces) == f.params.scrotum.present
    f.pile.undo()
    attendre(app, f)
    assert f.params.scrotum.present == present and f.act_scrotum.isChecked() == present
    bouton = next(b for b in afficher.boutons if b.text() == tr("Scrotum"))
    assert bouton.isChecked() == present          # le bouton suit l'action
    f.act_mesure.trigger()
    app.processEvents()
    assert f.scene.affichage.mesure and f.panneau_rendu.w_aff["mesure"].isChecked()
    assert "mesure" in f.scene._extras
    f.act_mesure.trigger()
    app.processEvents()
    assert not f.scene.affichage.mesure


def test_favoris(fenetre):
    """Ajouter le modèle aux favoris, le modifier, recharger le favori (annulable), renommer,
    supprimer. Le dossier des favoris est celui du test (à côté de config.ini)."""
    f, app, d = fenetre
    assert f.dossier_favoris == d / "favoris"
    attendre(app, f)
    f.params.details.veines_graine = 123
    f.appliquer_reglage("axe", "longueur_proximale", 5.5)
    attendre(app, f)
    fav = f.ajouter_favori("Essai favori")
    assert fav is not None and fav.chemin.exists() and fav.vignette.exists()
    pf = f.panneau_favoris
    assert [x.nom for x in pf.favoris()] == ["Essai favori"]
    assert pf.selection().chemin == fav.chemin
    # bouton ★ : nom déjà choisi (fichier ou favori) → ajouté sous ce nom, sans question
    assert not f.nom_au_hasard and f.bouton_etoile.isVisible()
    fav2 = f.ajouter_favori_rapide()
    assert fav2 is not None and fav2.nom == f.nom
    pf.supprimer(fav2)
    nom, chemin = f.nom, f.chemin
    f.changer_prenom()                            # prénom au hasard → le nom serait demandé
    assert f.nom_au_hasard
    f.nom, f.chemin = nom, chemin
    # menu Favoris : le favori y figure, un clic le charge
    f._remplir_menu_favoris()
    noms = [x.text() for x in f.menu_favoris.actions()]
    assert tr("Ajouter aux favoris…") in noms and tr("Gérer les favoris…") in noms and "Essai favori" in noms
    f.montrer_favoris()
    assert f.dialogue_favoris.isVisible()
    f.dialogue_favoris.close()
    f.appliquer_reglage("axe", "longueur_proximale", 3.0)
    f.scene.appliquer_materiau(peau="#123456")
    attendre(app, f)
    assert f.charger_favori(fav)
    attendre(app, f)
    assert f.params.axe.longueur_proximale == 5.5 and f.params.details.veines_graine == 123
    assert f.scene.materiau.peau != "#123456"
    f.pile.undo()
    attendre(app, f)
    assert f.params.axe.longueur_proximale == 3.0
    pf.filtre.setText("rien")
    assert pf.liste.item(0).isHidden()
    pf.filtre.setText("")
    fav = pf.renommer(fav, "Autre nom")
    assert [x.nom for x in pf.favoris()] == ["Autre nom"]
    f.mettre_a_jour_favori(fav)
    from modeleur.fichiers import favoris as FV
    assert FV.charger(fav)[0].axe.longueur_proximale == 3.0
    pf.supprimer(fav)
    assert pf.favoris() == [] and not fav.chemin.exists()


def test_disposition(fenetre):
    """Colonne de gauche : familles Forme, Peau & physique et Apparence ; à droite, seulement
    Schémas et Mesures ; Favoris et Réglages ne sont plus des panneaux."""
    from PySide6.QtWidgets import QDockWidget
    f, app, _ = fenetre
    fam = f.panneau.familles
    assert [fam.tabText(i).replace("&&", "&") for i in range(fam.count())] == [
        tr("Forme"), tr("Peau & physique"), tr("Apparence")]
    assert fam.widget(2) is f.panneau_rendu
    fam.setCurrentIndex(0)
    assert f.panneau.onglets.tabText(0) == tr("Posture")      # érection : premier onglet
    assert f.panneau.sections["Érection"].isVisibleTo(f.panneau.onglets.widget(0))
    fam.setCurrentIndex(1)
    textes = [f.panneau.onglets.tabText(i) for i in range(f.panneau.onglets.count())]
    assert textes == [tr("Prépuce"), tr("Veines"), tr("Physique"), tr("Couleurs de peau")]
    assert f.panneau_rendu.indexOf(f.panneau_rendu.panneau_couleurs) < 0
    fam.setCurrentIndex(2)
    assert f.panneau.filtre.isHidden()            # recherche : réglages du modèle seulement
    fam.setCurrentIndex(0)
    assert not f.panneau.filtre.isHidden()
    docks = {d.objectName() for d in f.findChildren(QDockWidget)}
    assert docks == {"dock_parametres", "dock_schemas", "dock_mesures"}
    # la recherche passe d'une famille à l'autre
    f.panneau.filtre.setText("orifice")
    assert fam.currentIndex() == 1 and f.panneau.onglets.tabText(f.panneau.onglets.currentIndex()).startswith(
        tr("Prépuce"))
    f.panneau.filtre.setText("")
    # montrer un réglage ouvre la bonne famille
    f.panneau.montrer("details", "veines")
    assert fam.currentIndex() == 1 and f.panneau.onglets.tabText(f.panneau.onglets.currentIndex()) == tr("Veines")
    # Apparence › Comparer depuis le menu Objet
    f._montrer_comparaison()
    assert fam.currentWidget() is f.panneau_rendu
    fam.setCurrentIndex(0)


def test_peau_continue_grisee_avec_le_coeur(fenetre):
    """Ancien mode « peau continue » : rangé dans Physique › Ancien modèle, grisé avec le cœur."""
    from modeleur.interface.organisation import ONGLETS
    f, app, _ = fenetre
    phys = next(secs for t, _, secs in ONGLETS if t == "Physique")
    ancien = next(cles for t, _, cles in phys if t == "Ancien modèle")
    assert ("prepuce", "peau_continue") in ancien and ("prepuce", "longueur_peau") in ancien
    coeur = f.params.scrotum.coeur
    f.params.scrotum.coeur = True
    f._maj_sans_effet()
    assert not f.panneau.widgets[("prepuce", "peau_continue")].isEnabled()
    f.params.scrotum.coeur = False
    f._maj_sans_effet()
    assert f.panneau.widgets[("prepuce", "peau_continue")].isEnabled()
    f.params.scrotum.coeur = coeur
    f._maj_sans_effet()


def test_nom_du_modele(fenetre):
    """Jamais « sans titre » : un nouveau modèle reçoit un prénom, repris par l'enregistrement."""
    from modeleur.fichiers.favoris import prenoms
    f, app, d = fenetre
    f.nouveau()
    assert f.chemin is None and f.nom.split(" ")[0] in prenoms()
    assert f.nom in f.windowTitle() and "sans titre" not in f.windowTitle()
    assert f._nom_base() and f._nom_base() != "modele"
    f.chemin = d / "Paul.json"
    f._titre()
    assert "Paul.json" in f.windowTitle()
    # autre prénom au hasard : menu (Ctrl+R) et bouton 🎲 de la boîte « nom »
    f.chemin = None
    avant = f.nom
    f.changer_prenom()
    assert f.nom != avant and f.nom in f.windowTitle()
    vus = []

    def boite(dlg):
        vus.append(dlg.champ.text())
        dlg.de.click()
        vus.append(dlg.champ.text())
        return dlg.champ.text(), False             # annulé : aucun favori ajouté
    f._dialogue_nom_test = boite
    try:
        assert f.ajouter_favori() is None
    finally:
        del f._dialogue_nom_test
    assert vus[0] == f.nom and vus[1] != vus[0] and vus[1] in prenoms()


def test_vues_gros_plans_et_sections(fenetre):
    """Nouveaux points de vue, gros plans, réinitialisation d'une section, lien schémas → curseur."""
    f, app, _ = fenetre
    attendre(app, f)
    from modeleur.fichiers.images import VUES_STANDARD
    from modeleur.interface.dialogues import NOMS_VUES
    for v in VUES_STANDARD:
        assert v in NOMS_VUES
        f.scene.vue(v)
    for nom in f.scene.GROS_PLANS:
        assert f.scene.gros_plan(nom), nom
        assert np.isfinite(f.scene.pl.camera.position).all()
    # réinitialiser une section : annulable, ne touche qu'à ses réglages
    f._sur_valeur("gland", "v_frein", 0.3)
    f._sur_valeur("axe", "longueur_proximale", 6.0)
    titre = "Dessous : frein et V ventral"
    from modeleur.interface.organisation import ONGLETS
    cles = [c for _, _, secs in ONGLETS for t, _, cs in secs if t == titre for c in cs]
    f.reinitialiser_cles(cles, titre)
    assert f.params.gland.v_frein == P.definition("gland", "v_frein")["defaut"]
    assert f.params.axe.longueur_proximale == 6.0
    f.pile.undo()
    assert f.params.gland.v_frein == 0.3
    # survol d'un réglage → planche ; clic sur une cote → curseur visible
    f.panneau.reglageSurvole.emit("scrotum", "ecartement")
    assert f.panneau_schemas.planche.code == "H"
    f.panneau_schemas.reglageChoisi.emit("scrotum", "ecartement")
    app.processEvents()
    assert f.panneau.onglets.tabText(f.panneau.onglets.currentIndex()) == tr("Scrotum")
    attendre(app, f)


def test_onglet_reglages(fenetre):
    """Fenêtre Préférences (menu Édition) : thème et taille du texte en direct, langue au
    redémarrage, cases reliées au menu Édition et aux schémas, disposition des panneaux rétablie."""
    from PySide6.QtCore import QSettings
    f, app, d = fenetre
    r = f.panneau_reglages
    f.montrer_preferences()
    assert f.dialogue_preferences.isVisible() and f.dialogue_preferences.windowTitle() == tr("Préférences")
    f.dialogue_preferences.close()
    # thème clair et texte plus grand : appliqués tout de suite, enregistrés
    r.theme.setCurrentIndex(r.theme.findData("clair"))
    r.taille.setValue(13)
    app.processEvents()
    assert app.font().pointSize() == 13 and "13pt" not in app.styleSheet() and "12pt" in app.styleSheet()
    assert app.palette().window().color().lightness() > 200
    ini = QSettings(str(d / "config.ini"), QSettings.IniFormat)
    assert ini.value("interface/theme") == "clair" and int(ini.value("interface/taille_texte")) == 13
    r.theme.setCurrentIndex(r.theme.findData("sombre"))
    r.taille.setValue(10)
    assert app.palette().window().color().lightness() < 80
    # langue : enregistrée, avis de redémarrage tant qu'elle diffère de la langue en service
    assert r.avis.isHidden()
    r.langue.setCurrentIndex(r.langue.findData("fr"))
    assert not r.avis.isHidden() and QSettings(str(d / "config.ini"), QSettings.IniFormat).value(
        "interface/langue") == "fr"
    r.langue.setCurrentIndex(r.langue.findData("en"))
    assert r.avis.isHidden()
    # aperçu allégé : case de l'onglet ↔ menu Édition
    r.apercu.setChecked(False)
    assert not f.apercu_pendant_glissement and not f.act_apercu.isChecked()
    f.act_apercu.setChecked(True)
    assert f.apercu_pendant_glissement and r.apercu.isChecked()
    # schémas : la case de l'onglet Schémas et celle des réglages restent d'accord
    f.panneau_schemas.suivre.setChecked(False)
    assert not r.suivre.isChecked()
    r.suivre.setChecked(True)
    assert f.panneau_schemas.suivre.isChecked()
    # disposition : un panneau fermé revient
    f.dock_mesures.close()
    f.retablir_disposition()
    app.processEvents()
    assert f.dock_mesures.isVisible() or f.dock_mesures.isVisibleTo(f)


def test_objet_de_comparaison(fenetre):
    """Choisir un objet le pose dans la scène, ajoute les rapports en tête de l'onglet Comparer
    et survit à l'export / import de l'état de la scène."""
    f, app, _ = fenetre
    attendre(app, f)
    p = f.panneau_rendu
    combo = p.w_aff["objet"]
    assert combo.currentData() == "" and not any(k.startswith("objet") for k in f.scene._extras)
    racines = lambda: [p.arbre_comparaison.topLevelItem(i).text(1)
                       for i in range(p.arbre_comparaison.topLevelItemCount())]
    assert len(racines()) == 4 and not any(tr("Comparé à : {nom}", nom="")[:5] in t for t in racines())
    combo.setCurrentIndex(combo.findData("canette"))
    attendre(app, f)
    assert f.scene.affichage.objet == "canette"
    assert {"objet_0", "objet_1", "objet_nom"} <= set(f.scene._extras)
    assert racines()[0] == tr("Comparé à : {nom}", nom=tr("Canette de soda 33 cl"))
    assert p.arbre_comparaison.topLevelItem(0).childCount() == 4
    # debout puis feuille A4 (graduations) : les anciens acteurs sont remplacés
    p.w_aff["objet_pose"].setCurrentIndex(p.w_aff["objet_pose"].findData("debout"))
    combo.setCurrentIndex(combo.findData("a4"))
    attendre(app, f)
    assert "objet_graduations" in f.scene._extras and "objet_2" not in f.scene._extras
    etat = f.scene.exporter_etat()
    assert etat["affichage"]["objet"] == "a4" and etat["affichage"]["objet_pose"] == "debout"
    # le menu « Objet ▾ » de la barre choisit aussi l'objet
    act = next(a for a in f.bouton_objet.menu().actions() if a.text() == tr("Banane"))
    act.trigger()
    attendre(app, f)
    assert combo.currentData() == "banane" and f.scene.affichage.objet == "banane"
    f.scene.importer_etat(etat)
    p.synchroniser()
    assert combo.currentData() == "a4"
    combo.setCurrentIndex(combo.findData(""))
    attendre(app, f)
    assert not any(k.startswith("objet") for k in f.scene._extras)
    assert len(racines()) == 4


def test_verrous_et_defauts_du_modele(fenetre):
    """Cadenas : bloque la section. Épingle : les valeurs actuelles deviennent la cible de ↺
    (section et curseur) ; « valeurs d'origine » et « Nouveau » rendent les défauts de base.
    Les deux sont enregistrés avec le modèle (fichier et favori)."""
    from modeleur.parametres import definition
    from modeleur.interface.organisation import ONGLETS
    f, app, d = fenetre
    pn = f.panneau
    titre, _, cles = ONGLETS[0][2][0]
    g, c = next(k for k in cles if definition(*k)["type"] != "bool")
    base = definition(g, c)["defaut"]
    w = pn.widgets[(g, c)]
    cadenas, epingle, raz, _ = pn._boutons_section[titre]
    # cadenas
    cadenas.click()
    assert pn.verrous() == [titre] and not w.isEnabled() and not raz.isEnabled() and f.modifie
    cadenas.click()
    assert pn.verrous() == [] and w.isEnabled() and raz.isEnabled()
    # épingle : une autre valeur devient le défaut du modèle
    autre = w.meta["mini"] + (w.meta["maxi"] - w.meta["mini"]) * 0.8
    w.champ.setValue(autre)
    v = f.params.lire(g, c)
    assert v != base
    epingle.click()
    assert f.defauts_modele[(g, c)] == v
    w.champ.setValue(base)
    raz.click()                                  # ↺ de la section → défaut du modèle
    assert f.params.lire(g, c) == v
    w.champ.setValue(base)
    w.raz.click()                                # ↺ du curseur aussi
    assert f.params.lire(g, c) == v
    pn.reglagesOrigine.emit(list(cles), titre)   # menu de l'épingle : valeurs d'origine
    assert f.params.lire(g, c) == base
    f.pile.undo()
    assert f.params.lire(g, c) == v
    # enregistré avec le modèle, relu à l'ouverture
    pn.verrouiller(titre, True)
    f.chemin = d / "defauts.json"
    assert f.enregistrer()
    f.nouveau()
    assert f.defauts_modele == {} and pn.verrous() == [] and f.params.lire(g, c) == base
    assert w.defaut == base
    f.ouvrir(d / "defauts.json")
    assert f.defauts_modele[(g, c)] == v and pn.verrous() == [titre] and not w.isEnabled()
    # favori : même chose
    fav = f.ajouter_favori("Défauts")
    f.nouveau()
    assert f.charger_favori(fav)
    assert f.defauts_modele[(g, c)] == v and pn.verrous() == [titre]
    pn.defautModeleOublie.emit(list(cles), titre)
    assert (g, c) not in f.defauts_modele and w.defaut == base
    pn.verrouiller(titre, False)
    f.nouveau()


def test_rotation_axes_verrouillables(fenetre):
    """Glisser-gauche dans la vue : platine par défaut (horizon droit), axes bloqués depuis le
    panneau du coin (Z seul : rotation dans le plan Oxy), choix enregistré, ⟲ redresse."""
    from PySide6.QtCore import QSettings
    from modeleur.rendu.navigation import repere_camera
    f, app, d = fenetre
    attendre(app, f)
    c = f.commandes_rotation
    assert c.parent() is f.vue3d and c.isVisible() and c.libres() == (True, True, False)
    iren = f.vue3d.iren.interactor
    cam = f.vue3d.camera

    def glisser(dx, dy):
        iren.SetEventInformation(200, 200, 0, 0)
        iren.InvokeEvent("LeftButtonPressEvent")
        for k in range(1, 6):
            iren.SetEventInformation(200 + dx * k // 5, 200 + dy * k // 5, 0, 0)
            iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    p0 = np.array(cam.position)
    glisser(150, 400)
    p1 = np.array(cam.position)
    assert not np.allclose(p0, p1)
    v, droite, haut = repere_camera(cam.position, cam.focal_point, cam.up)
    assert abs(droite[1]) < 1e-6 and haut[1] > 0          # horizon droit, pas à l'envers
    # seulement Z : la caméra tourne autour de l'axe Z passant par le point visé
    c.boutons["x"].click()
    c.boutons["y"].click()
    c.boutons["z"].click()
    assert c.libres() == (False, False, True) and f.navigation.libres == [False, False, True]
    assert QSettings(str(d / "config.ini"), QSettings.IniFormat).value("interface/rotation_libres") == "001"
    fz = np.array(cam.focal_point)
    avant = np.array(cam.position) - fz
    glisser(120, -60)
    apres = np.array(cam.position) - fz
    assert apres[2] == pytest.approx(avant[2], abs=1e-6) and not np.allclose(avant, apres)
    c.redresser.click()
    assert abs(repere_camera(cam.position, cam.focal_point, cam.up)[1][1]) < 1e-6
    # tout bloqué : le glisser-gauche ne tourne plus
    c.boutons["z"].click()
    p = np.array(cam.position)
    glisser(100, 100)
    assert np.allclose(np.array(cam.position), p)
    c.definir((True, True, False))
    f.navigation.libres = [True, True, False]


def test_aucun_texte_sans_traduction(fenetre):
    """Après tous les essais de l'interface (et l'ouverture des boîtes d'export), aucun texte
    n'a été demandé à `tr()` sans traduction anglaise."""
    from modeleur import i18n
    from modeleur.interface.dialogues import DialogueImages, DialogueMaillage
    f, app, d = fenetre
    attendre(app, f)
    assert i18n.langue() == "en"
    DialogueImages(d, "x", f).deleteLater()
    DialogueMaillage(list(f.modele.pieces), d, "x", f).deleteLater()
    f.analyser_qualite()
    f.dock_mesures.show()
    f._maj_mesures()
    assert not i18n.MANQUANTS, sorted(i18n.MANQUANTS)


def test_onglet_couleurs(fenetre):
    """Onglet Couleurs : emplacements ajoutés / retirés, zone réassignée, netteté, affichage des
    zones et survol ; le tout enregistré avec l'état de la scène."""
    from PySide6.QtCore import QEvent
    from modeleur.rendu import zones as Z
    f, app, _ = fenetre
    attendre(app, f)
    pr = f.panneau_rendu
    pc = pr.panneau_couleurs
    s = f.scene
    f.panneau.montrer_page(pc)                    # Peau & physique › Couleurs de peau
    assert f.panneau.page_courante() is pc
    nb = Z.nombre_emplacements(s.materiau)
    pc.ajouter_emplacement()
    assert Z.nombre_emplacements(s.materiau) == nb + 1 and nb + 1 in pc.w_emp
    pc.w_emp[nb + 1].definir("#302020")
    pc.w_emp[nb + 1].couleurChangee.emit("#302020")
    combo, nette = pc.w_zone["bande"]
    combo.setCurrentIndex(nb + 1)
    nette.definir(90)
    nette.valeurChangee.emit(90.0)
    assert s.materiau.zones["bande"] == nb + 1 and s.materiau.nettete["bande"] == pytest.approx(0.9)
    assert Z.couleur_emplacement(s.materiau, nb + 1) == "#302020"
    # affichage des zones et survol
    pc.case_zones.setChecked(True)
    assert s.zones_visibles
    QApplication.sendEvent(pc.w_zone["gland"][0], QEvent(QEvent.Enter))
    assert s.zone_survolee == "gland"
    QApplication.sendEvent(pc.w_zone["gland"][0], QEvent(QEvent.Leave))
    assert s.zone_survolee is None
    f.panneau.onglets.setCurrentIndex(0)          # autre onglet : retour aux vraies couleurs
    assert not s.zones_visibles and not pc.case_zones.isChecked()
    # enregistré avec la scène
    etat = s.exporter_etat()
    s.importer_etat(etat)
    assert s.materiau.zones["bande"] == nb + 1 and s.materiau.emplacements_sup[-1] == "#302020"
    pr.synchroniser()
    assert pc.w_zone["bande"][0].currentIndex() == nb + 1
    # retirer l'emplacement : la zone reprend la couleur du dessous
    pc.retirer_emplacement(nb + 1)
    assert Z.nombre_emplacements(s.materiau) == nb and Z.emplacement_de(s.materiau, "bande") == 0
