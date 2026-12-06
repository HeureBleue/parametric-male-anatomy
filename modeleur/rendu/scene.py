"""Moteur de rendu : scène PyVista / VTK pilotée par des réglages d'affichage.

La scène ne connaît que des `Modele` (sortie du moteur géométrique) et des réglages
(dataclasses ci-dessous). Elle ne dépend pas de Qt : on peut l'utiliser avec un
`pv.Plotter` hors écran comme avec le `QtInteractor` de l'interface.

Mise à jour rapide : tant que la topologie ne change pas (même résolution), les
maillages VTK existants sont modifiés en place (points, normales, couleurs) au lieu
d'être recréés ; les filtres attachés (silhouette, lignes) suivent automatiquement.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import pyvista as pv
import vtk

from ..geometrie.maillage import topologie_grille
from ..geometrie.verge import REGIONS
from ..i18n import tr
from . import peau

COULEURS_REGIONS = ["#8c8c8c", "#b3916e", "#d9a07a", "#7a5cc0", "#e05d5d", "#f0a8a0",
                    "#3d7bd9", "#5fb36b", "#c9a227"]


# couleurs des repères (conventions du schéma : plans en rouge, axes et constructions en bleu)
COULEUR_PLAN = "#e0565f"
COULEUR_AXE = "#5aa0e6"
COULEUR_CONSTRUCTION = "#7db7f0"
COULEUR_SOUS_CUTANE = "#d9ab8c"   # peau et dartos vus en coupe


# =========================================================================== réglages
@dataclass
class Affichage:
    mode: str = "Surface"                 # Surface | Surface + arêtes | Fil de fer | Points
    lisse: bool = True
    couleurs: str = "Matériau"            # Matériau | Régions | Courbure moyenne | Normales
    isolignes: bool = False
    pas_sections: int = 8
    pas_meridiens: int = 8
    silhouette: bool = False
    epaisseur_traits: float = 2.0
    axe: bool = False
    schema: bool = False                  # plans de référence et constructions du schéma
    repere: bool = True
    grille: bool = False
    regle: bool = False
    mesure: bool = False                  # règle posée sur le dos (longueur mesurée)
    coupe_sagittale: bool = False
    coupe_decalage: float = 0.0           # cm, position latérale du plan sagittal (0 : plan médian)
    coupe_transversale: bool = False
    coupe_position: float = 50.0          # %, position du plan transversal (0 : pubis, 100 : pointe)
    anatomie: bool = False                # organes internes (corps caverneux, spongieux, urètre…)
    objet: str = ""                       # objet de comparaison (clé de comparaison.OBJETS, "" : aucun)
    objet_pose: str = "le_long"           # le_long (couché à côté de la verge) | debout (sur le sol)
    couleur_aretes: str = "#3a2a2a"


def _zones():
    from . import zones
    return zones


@dataclass
class Materiau:
    prereglage: str = "Peau claire"
    peau: str = "#dbb6a7"
    gland: str = "#bb8590"
    teinte_gland: float = 0.55
    scrotum: str = "#b48a80"
    ambiante: float = 0.12
    diffuse: float = 0.9
    speculaire: float = 0.35
    brillance: float = 24.0
    opacite: float = 1.0
    pbr: bool = False
    metal: float = 0.0
    rugosite: float = 0.55
    # peau (voir rendu/peau.py)
    rendu_peau: bool = True               # éclairage de peau (diffusion, Fresnel, micro-relief)
    diffusion: float = 0.6                # diffusion sous-cutanée
    veloute: float = 0.3
    micro_relief: float = 0.5             # pores et fines lignes
    teinte_veines: float = 0.5            # veines vues par transparence
    variation: float = 0.5                # variations de pigmentation
    humidite: float = 0.6                 # muqueuses (gland, méat, feuillet interne) : reflet humide
    occlusion: float = 0.6                # creux, plis et sillons assombris
    # textures de peau (rendu/peau.py, donnees/textures_peau.json) : désactivées, le rendu
    # procédural seul sert de témoin
    textures: bool = False
    texture_couleur: float = 0.6          # grain de couleur (rapport à la moyenne de la texture)
    texture_rugosite: float = 0.5         # reflet modulé par la rugosité
    texture_relief: float = 0.4           # relief des cartes de normales
    texture_echelle: float = 1.0          # taille du grain (× donnees/textures_peau.json)
    carnation: str = ""                   # palette de la bibliothèque ("" : couleurs libres)
    # zones de couleur (rendu/zones.py, donnees/zones_couleur.json) : peau, gland et scrotum sont
    # les emplacements 1 à 3 ; les suivants ici ("" : couleur dérivée)
    emplacements_sup: list = field(default_factory=lambda: _zones().emplacements_sup_par_defaut())
    zones: dict = field(default_factory=dict)          # zone → emplacement (absente : défaut)
    nettete: dict = field(default_factory=dict)        # zone → netteté du bord, 0–1 (absente : défaut)


def _charger_materiaux() -> dict:
    """Préréglages de matériau de donnees/materiaux.json (chaque entrée part de sa « base »)."""
    from ..donnees import lire_json
    d = lire_json("materiaux.json")
    bases = d.get("bases", {})
    champs = set(Materiau.__dataclass_fields__)
    out = {}
    for nom, e in d.get("materiaux", {}).items():
        v = dict(bases.get(e.get("base"), {}))
        v.update({k: x for k, x in e.items() if k != "base"})
        out[nom] = {k: x for k, x in v.items() if k in champs}
    return out


MATERIAUX = _charger_materiaux()


@dataclass
class Eclairage:
    prereglage: str = "Studio"            # Studio | Face | Rasante | Contre-jour | Kit VTK
    intensite: float = 1.0
    azimut: float = 35.0                  # lumière principale, degrés, relative à la caméra
    elevation: float = 30.0
    occlusion: bool = False               # occlusion ambiante (SSAO)
    fond_haut: str = "#4a4f57"
    fond_bas: str = "#1d1f23"


@dataclass
class Reference:
    chemin: str = ""
    visible: bool = True
    mode: str = "Plan 3D"                 # Plan 3D | Arrière-plan
    orientation: str = "Profil"           # Profil | Face | Dessus
    largeur: float = 30.0                 # cm
    decalage_h: float = 0.0
    decalage_v: float = 0.0
    profondeur: float = 12.0              # distance derrière l'origine
    rotation: float = 0.0
    miroir: bool = False
    opacite: float = 0.6


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


# =========================================================================== scène
class Scene:
    def __init__(self, plotter):
        self.pl = plotter
        self.affichage = Affichage()
        self.materiau = Materiau()
        self.eclairage = Eclairage()
        self.reference = Reference()
        self.modele = None
        self.maillages: dict[str, pv.PolyData] = {}
        self.acteurs: dict[str, object] = {}
        self._signature = None
        self._extras: dict[str, object] = {}   # isolignes, silhouette, axe, règle...
        self._lignes_iso = None
        self._ref_acteur = None
        self._ref_texture = None
        self._ref_fond = False
        self._camera_initialisee = False
        self._ssao_actif = False
        self._ssao_suspendu = False
        self.zones_visibles = False             # onglet Couleurs : zones en fausses couleurs
        self.zone_survolee: str | None = None   # zone surlignée (survol de sa ligne)
        self._anat: dict[str, object] = {}     # acteurs des organes internes et des faces de coupe
        self.appliquer_eclairage(rendre=False)

    # ------------------------------------------------------------------ modèle
    def afficher(self, modele, recentrer=False):
        """Affiche un nouveau modèle (mise à jour en place si possible)."""
        self.modele = modele
        sig = modele.signature_topologie()
        if sig != self._signature or set(self.maillages) != set(modele.pieces):
            self._signature = sig
            self._reconstruire_acteurs()
        else:
            for nom, piece in modele.pieces.items():
                m = self.maillages[nom]
                m.points = piece.points
                m.point_data["Normals"] = piece.normales
                m.point_data.active_normals_name = "Normals"
                self._donnees_couleurs(nom, m, piece)
                if "detail" in m.point_data:
                    m.point_data["detail"] = peau.detail(nom, piece)
                    m.point_data["humide"] = peau.humide(nom, piece)
                if "materielle" in m.point_data:
                    m.point_data["materielle"], m.point_data["materielle_sac"] = peau.materielles(nom, piece)
                    m.point_data["zones_tex"] = peau.zones_texture(nom, piece)
            self._appliquer_coupe()
            self._reconstruire_anatomie()
            self._maj_extras()
        if recentrer or not self._camera_initialisee:
            self.vue("trois_quarts")
            self._camera_initialisee = True
        if self.affichage.grille:
            self.pl.update_bounds_axes()
        self.pl.render()

    def _polydata(self, piece):
        m = pv.PolyData(piece.points.copy(), faces=piece.faces_vtk())
        m.point_data["Normals"] = piece.normales
        m.point_data.active_normals_name = "Normals"
        for k in ("region", "poids_gland"):
            if k in piece.attributs:
                m.point_data[k] = piece.attributs[k]
        return m

    def _donnees_couleurs(self, nom, m, piece):
        mode = self.affichage.couleurs
        if mode == "Matériau":
            m.point_data["rgb"] = self._rgb_materiau(nom, piece)
        elif mode == "Régions":
            m.point_data["region"] = piece.attributs["region"].astype(float)
        elif mode == "Courbure moyenne":
            c = m.curvature("mean")
            m.point_data["courbure"] = np.clip(c, -2.0, 2.0)
        elif mode == "Normales":
            m.point_data["rgb"] = np.round((piece.normales * 0.5 + 0.5) * 255).astype(np.uint8)

    def _rgb_materiau(self, nom, piece):
        from . import zones
        if self.zones_visibles or self.zone_survolee:
            return zones.apercu(nom, piece, self.materiau, peau.lisseur(piece),
                                fausses_couleurs=self.zones_visibles, survol=self.zone_survolee,
                                base=None if self.zones_visibles else peau.couleurs(nom, piece, self.materiau))
        return peau.couleurs(nom, piece, self.materiau)

    def montrer_zones(self, visibles=None, survol=False):
        """Onglet Couleurs : zones en fausses couleurs et/ou une zone surlignée (survol=None : aucune)."""
        if visibles is not None:
            self.zones_visibles = bool(visibles)
        if survol is not False:
            self.zone_survolee = survol
        self._maj_rgb()

    def _maj_rgb(self):
        if self.modele is None or self.affichage.couleurs != "Matériau":
            return
        for nom, m in self.maillages.items():
            if nom in self.modele.pieces:
                m.point_data["rgb"] = self._rgb_materiau(nom, self.modele.pieces[nom])
        self.pl.render()

    # ------------------------------------------------------------------ peau (GLSL)
    def _shader_peau_actif(self):
        mt = self.materiau
        return mt.rendu_peau and not mt.pbr and self.affichage.couleurs == "Matériau" \
            and self.affichage.mode in ("Surface", "Surface + arêtes") \
            and not (self.affichage.anatomie and not self.plans_coupe())   # peau translucide : rendu simple

    def _textures_actives(self):
        return self.materiau.textures and self._shader_peau_actif() and peau.textures_disponibles()

    def _preparer_peau(self, nom, acteur, m, piece):
        """Remplace le mappeur de pyvista par un vtkPolyDataMapper OpenGL : lui seul sait
        transmettre au shader l'attribut « detail » (quantité de micro-relief)."""
        m.point_data["detail"] = peau.detail(nom, piece)
        m.point_data["humide"] = peau.humide(nom, piece)
        vm = vtk.vtkPolyDataMapper()
        vm.SetInputData(m)
        vm.ScalarVisibilityOn()
        vm.SetScalarModeToUsePointFieldData()
        vm.SelectColorArray("rgb")
        vm.SetColorModeToDirectScalars()
        vm.MapDataArrayToVertexAttribute("detailMC", "detail", vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, -1)
        vm.MapDataArrayToVertexAttribute("humideMC", "humide", vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, -1)
        if self._textures_actives():
            m.point_data["materielle"], m.point_data["materielle_sac"] = peau.materielles(nom, piece)
            m.point_data["zones_tex"] = peau.zones_texture(nom, piece)
            vm.MapDataArrayToVertexAttribute("matMC", "materielle", vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, -1)
            vm.MapDataArrayToVertexAttribute("sacMC", "materielle_sac", vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, -1)
            vm.MapDataArrayToVertexAttribute("zonesMC", "zones_tex", vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, -1)
            for cle, t in peau.textures(self.materiau.carnation)[0].items():
                acteur.GetProperty().SetTexture(cle, t)
        acteur.SetMapper(vm)

    def _appliquer_shaders(self):
        """(Re)génère l'éclairage de peau pour le nombre de lumières courant."""
        n = peau.nombre_lumieres(self.pl.renderer)
        for nom, a in self.acteurs.items():
            sp = a.GetShaderProperty()
            sp.ClearAllVertexShaderReplacements()
            sp.ClearAllFragmentShaderReplacements()
            if n is None or not self._shader_peau_actif() or "detail" not in self.maillages[nom].point_data:
                continue
            tex = self._textures_actives() and "materielle" in self.maillages[nom].point_data
            sp.AddVertexShaderReplacement("//VTK::Normal::Dec", True,
                                          peau.VS_DEC + (peau.VS_DEC_TEX if tex else ""), False)
            sp.AddVertexShaderReplacement("//VTK::Normal::Impl", True,
                                          peau.VS_IMPL + (peau.VS_IMPL_TEX if tex else ""), False)
            sp.AddFragmentShaderReplacement("//VTK::Normal::Dec", True,
                                            peau.FS_DEC + (peau.FS_DEC_TEX if tex else ""), False)
            sp.AddFragmentShaderReplacement("//VTK::Light::Impl", False, peau.fs_impl(n, tex), False)
            self._uniformes_peau(a)

    def _uniformes_peau(self, acteur):
        mt = self.materiau
        u = acteur.GetShaderProperty().GetFragmentCustomUniforms()
        u.SetUniformf("peauDiffusion", float(mt.diffusion))
        u.SetUniformf("peauVeloute", float(mt.veloute))
        u.SetUniformf("peauRelief", float(2.0 * mt.micro_relief))
        u.SetUniformf("peauHumidite", float(mt.humidite))
        if self._textures_actives():
            c = peau.config_textures()
            moy_c, moy_r = peau.textures(mt.carnation)[1]
            for i, mc in enumerate(moy_c):
                u.SetUniform3f(f"texMoyC{i}", [float(x) for x in np.maximum(mc, 1e-3)])
            u.SetUniform4f("texMoyR", [float(x) for x in moy_r])
            u.SetUniformf("texEchelle", float(c["echelle_cm"]) * max(float(mt.texture_echelle), 0.05))
            u.SetUniformf("texPente", float(c["pente"]))
            u.SetUniformf("texCouleur", float(mt.texture_couleur))
            u.SetUniformf("texRugosite", float(mt.texture_rugosite))
            u.SetUniformf("texRelief", float(mt.texture_relief))

    def _reconstruire_acteurs(self):
        for a in self.acteurs.values():
            self.pl.remove_actor(a, render=False)
        self.acteurs.clear()
        self.maillages.clear()
        if self.modele is None:
            return
        aff, mt = self.affichage, self.materiau
        for nom, piece in self.modele.pieces.items():
            m = self._polydata(piece)
            self._donnees_couleurs(nom, m, piece)
            kw = dict(show_edges=aff.mode == "Surface + arêtes", edge_color=aff.couleur_aretes,
                      ambient=mt.ambiante, diffuse=mt.diffuse, specular=mt.speculaire,
                      specular_power=mt.brillance, opacity=mt.opacite, name=f"piece_{nom}",
                      reset_camera=False, show_scalar_bar=False, render=False)
            if aff.couleurs in ("Matériau", "Normales"):
                kw.update(scalars="rgb", rgb=True)
            elif aff.couleurs == "Régions":
                kw.update(scalars="region", cmap=COULEURS_REGIONS, clim=(-0.5, len(REGIONS) - 0.5),
                          n_colors=len(REGIONS))
            elif aff.couleurs == "Courbure moyenne":
                kw.update(scalars="courbure", cmap="coolwarm", clim=(-0.8, 0.8))
            if aff.mode == "Fil de fer":
                kw["style"] = "wireframe"
            elif aff.mode == "Points":
                kw.update(style="points", point_size=3)
            acteur = self.pl.add_mesh(m, **kw)
            if self._shader_peau_actif():
                self._preparer_peau(nom, acteur, m, piece)
            self._appliquer_proprietes(acteur)
            self.acteurs[nom] = acteur
            self.maillages[nom] = m
        self._appliquer_shaders()
        self._appliquer_coupe()
        self._reconstruire_anatomie()
        self._reconstruire_extras()

    def _appliquer_proprietes(self, acteur):
        aff, mt = self.affichage, self.materiau
        prop = acteur.prop
        if mt.pbr:
            prop.interpolation = "pbr"
            prop.metallic = mt.metal
            prop.roughness = mt.rugosite
        else:
            prop.interpolation = "phong" if aff.lisse else "flat"
        prop.ambient = mt.ambiante
        prop.diffuse = mt.diffuse
        prop.specular = mt.speculaire
        prop.specular_power = mt.brillance
        prop.opacity = mt.opacite
        if aff.anatomie and not self.plans_coupe():
            prop.opacity = min(mt.opacite, 0.3)      # peau translucide : organes visibles
        prop.show_edges = aff.mode == "Surface + arêtes"
        prop.edge_color = aff.couleur_aretes
        prop.line_width = 1.0
        # face interne visible en coupe : couleur sombre distincte
        bp = vtk.vtkProperty()
        bp.SetColor(0.35, 0.18, 0.18)
        bp.SetAmbient(0.4)
        acteur.SetBackfaceProperty(bp)

    def plans_coupe(self) -> list:
        """Plans de coupe actifs : (origine, normale), la normale pointant vers la partie gardée."""
        aff, plans = self.affichage, []
        if self.modele is None:
            return plans
        if aff.coupe_sagittale:
            # garde la moitié gauche du sujet (x ≥ décalage) : la vue « Côté » regarde la face coupée
            plans.append((np.array([aff.coupe_decalage, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])))
        if aff.coupe_transversale:
            ctx = self.modele.contexte
            L = ctx["profil"].L if ctx else self.modele.axe.longueur
            a = float(np.clip(aff.coupe_position, 0.0, 100.0)) / 100.0 * L
            C, T, _, _ = self.modele.axe.evaluer(np.array([a]))
            plans.append((C[0], -T[0]))   # garde la partie proximale, vue depuis la pointe
        return plans

    def _appliquer_coupe(self):
        plans = self.plans_coupe()
        for a in self.acteurs.values():
            mapper = a.GetMapper()
            mapper.RemoveAllClippingPlanes()
            for o, n in plans:
                plan = vtk.vtkPlane()
                plan.SetOrigin(*o)
                plan.SetNormal(*n)
                mapper.AddClippingPlane(plan)

    # ------------------------------------------------------------------ anatomie interne
    def _retirer_anatomie(self):
        for a in self._anat.values():
            self.pl.remove_actor(a, render=False)
        self._anat.clear()

    @staticmethod
    def _couper(m, plans, marge=0.0):
        """Coupe un maillage fermé et bouche les ouvertures (faces de coupe pleines)."""
        for o, n in plans:
            if m.n_points == 0:
                break
            m = m.clip_closed_surface(normal=n, origin=o - n * marge)
        return m

    def _reconstruire_anatomie(self):
        """Organes internes (si demandés) et faces de coupe pleines de la peau."""
        self._retirer_anatomie()
        aff = self.affichage
        if self.modele is None or not aff.anatomie:
            return
        if not self.plans_coupe() and not getattr(self, "_peeling", False):
            self.pl.enable_depth_peeling(number_of_peels=6)   # peau translucide bien triée
            self._peeling = True
        from ..geometrie.anatomie import ORGANES
        plans = self.plans_coupe()
        kw = dict(reset_camera=False, render=False, show_scalar_bar=False, smooth_shading=True,
                  ambient=0.25, diffuse=0.8, specular=0.15, specular_power=20)
        for nom, piece in self.modele.anatomie().items():
            libelle, couleur, rang = ORGANES[nom]
            m = pv.PolyData(piece.points, faces=piece.faces_vtk())
            if plans:
                try:
                    m = self._couper(m, plans, 0.004 * rang)
                except Exception:
                    continue
                if m.n_points == 0:
                    continue
                kw_m = dict(kw, split_sharp_edges=True)
            else:
                m.point_data["Normals"] = piece.normales
                kw_m = kw
            if not plans and nom == "buck":
                kw_m = dict(kw_m, opacity=0.3)   # gaine translucide : on voit les corps dedans
            self._anat[nom] = self.pl.add_mesh(m, color=couleur, name=f"anat_{nom}", **kw_m)
        if plans:
            # faces de coupe de la peau et du tissu sous-cutané (le reste de la peau est coupé
            # par les plans du mappeur, sans bouchage)
            for nom, piece in self.modele.pieces.items():
                try:
                    m = self._couper(pv.PolyData(piece.points, faces=piece.faces_vtk()), plans)
                except Exception:
                    continue
                if m.n_cells == 0:
                    continue
                d = np.min([np.abs((m.points - o) @ n) for o, n in plans], axis=0)
                sur_plan = d < 1e-4
                m = m.triangulate()
                faces = m.faces.reshape(-1, 4)[:, 1:]
                cellules = np.nonzero(sur_plan[faces].all(axis=1))[0]
                if len(cellules) == 0:
                    continue
                bouchon = m.extract_cells(cellules).extract_surface(algorithm="dataset_surface")
                self._anat[f"bouchon_{nom}"] = self.pl.add_mesh(
                    bouchon, color=COULEUR_SOUS_CUTANE, name=f"anat_bouchon_{nom}",
                    reset_camera=False, render=False, ambient=0.3, diffuse=0.75, specular=0.0)

    # ------------------------------------------------------------------ extras
    def _retirer_extras(self):
        for a in self._extras.values():
            try:
                self.pl.remove_actor(a, render=False)
            except Exception:
                pass
        self._extras.clear()
        self._lignes_iso = None
        try:
            self.pl.remove_bounds_axes()
        except Exception:
            pass

    def _reconstruire_extras(self):
        self._retirer_extras()
        if self.modele is None:
            return
        aff = self.affichage
        verge = self.modele.reperes.get("surface_parametrique", self.modele.pieces["verge"])
        if aff.isolignes and verge.grille:
            self._lignes_iso = pv.PolyData(verge.points.copy(), lines=self._lignes_grille(verge))
            self._extras["iso"] = self.pl.add_mesh(self._lignes_iso, color="#202020", line_width=aff.epaisseur_traits,
                                                   name="isolignes", reset_camera=False, render=False,
                                                   lighting=False)
        if aff.silhouette:
            for nom, m in self.maillages.items():
                self._extras[f"sil_{nom}"] = self.pl.add_silhouette(m, color="black",
                                                                    line_width=aff.epaisseur_traits + 1)
        if aff.axe:
            self._extras["axe"] = self.pl.add_mesh(self._ligne_axe(), color=COULEUR_AXE, line_width=3,
                                                   name="axe", reset_camera=False, render=False, lighting=False)
        if aff.schema:
            self._ajouter_schema()
        if aff.repere:
            self.pl.add_axes(interactive=False, line_width=2, labels_off=False)
        else:
            self.pl.hide_axes()
        if aff.grille:
            self.pl.show_grid(xtitle="X (cm)", ytitle="Y (cm)", ztitle="Z (cm)", color="#c0c0c0",
                              font_size=9)
        if aff.regle:
            # règle posée au sol dans le plan médian, de 0 à 10 cm en avant du plan pubien
            # (z = 0) : elle passe sous le modèle et ne le recouvre pas de profil ni de
            # trois-quarts ; de face elle est vue par la tranche
            b = np.array(self.pl.bounds)
            y = b[2] - 1.0
            regle = self.pl.add_ruler((0.0, y, 0.0), (0.0, y, 10.0), title="cm",
                                      number_labels=6, number_minor_ticks=1, label_format="%.0f",
                                      flip_range=False, tick_color="#e0e0e0")
            regle.SetTitlePosition(1.08)      # titre au bout, pas sur une graduation
            self._extras["regle"] = regle
        if aff.mesure and "regle_dorsale" in self.modele.reperes:
            self._ajouter_regle_dorsale(self.modele.reperes["regle_dorsale"])
        self._ajouter_objet()

    def _ajouter_objet(self):
        """Objet de comparaison posé à côté du modèle (voir rendu/objets.py)."""
        from ..comparaison import OBJETS
        from . import objets as OB
        for cle in [k for k in self._extras if k.startswith("objet")]:
            self.pl.remove_actor(self._extras.pop(cle), render=False)
        cle = self.affichage.objet
        if cle not in OBJETS or self.modele is None:
            return
        X = np.concatenate([p.points for p in self.modele.pieces.values()])
        devant = X[X[:, 2] > 0.3]                    # devant la paroi pubienne : tige et scrotum
        Y = devant if len(devant) else X
        bornes = (Y[:, 0].min(), Y[:, 0].max(), X[:, 1].min(), X[:, 1].max(), X[:, 2].min(), X[:, 2].max())
        regle = (self.modele.reperes or {}).get("regle_dorsale")
        if self.affichage.objet_pose != "debout" and regle is not None:
            M = OB.placement_le_long(cle, regle, X)     # parallèle à l'axe principal de la verge
        else:
            M = OB.placement(cle, bornes, self.affichage.objet_pose)
        haut = -np.inf
        for i, (m, couleur, opacite) in enumerate(OB.maillages(cle)):
            m = m.transform(M, inplace=False)
            haut = max(haut, m.bounds[3])
            lignes = m.n_lines > 0 and m.n_cells == m.n_lines
            self._extras[f"objet_{i}"] = self.pl.add_mesh(
                m, color=couleur, opacity=opacite, name=f"objet_{i}", reset_camera=False, render=False,
                smooth_shading=not lignes, line_width=1.5 if lignes else None, lighting=not lignes,
                specular=0.3, specular_power=30)
        o = OBJETS[cle]
        if o.forme == "feuille":
            pts, txt = OB.etiquettes_feuille(o)
            pts = pts @ M[:3, :3].T + M[:3, 3]
            self._extras["objet_graduations"] = self.pl.add_point_labels(
                pts, txt, font_size=10, text_color="#303030", shape=None, show_points=False,
                always_visible=False, name="objet_graduations", reset_camera=False, render=False)
        centre = M[:3, :3] @ np.array([0.0, 0.0, o.longueur / 2]) + M[:3, 3]
        self._extras["objet_nom"] = self.pl.add_point_labels(
            np.array([[centre[0], haut + 1.2, centre[2]]]), [tr(o.nom)], font_size=11, text_color="#e8e8e8",
            shape=None, show_points=False, always_visible=True, name="objet_nom", reset_camera=False,
            render=False)

    def _ajouter_regle_dorsale(self, r):
        """Règle droite posée sur le dos : zéro à la jonction pubis / verge, graduation lue en
        face de la pointe du gland (voir geometrie.verge._regle_dorsale)."""
        J, d, n, L = r["origine"], r["direction"], r["normale"], r["longueur"]
        h = r["hauteur"]
        debut = J + h * n
        fin = debut + np.ceil(L + 0.5) * d
        regle = self.pl.add_ruler(debut, fin, title="", number_labels=int(np.ceil(L + 0.5)) // 2 + 1,
                                  number_minor_ticks=1, label_format="%.0f", flip_range=False,
                                  tick_color="#f0d060")
        regle.GetProperty().SetColor(0.95, 0.82, 0.38)
        regle.SetRange(0.0, float(np.ceil(L + 0.5)))
        self._extras["mesure"] = regle
        pointe = debut + L * d
        seg = pv.PolyData(np.array([J, debut, pointe, pointe - h * n]), lines=np.array([2, 0, 1, 2, 2, 3]))
        self._extras["mesure_traits"] = self.pl.add_mesh(seg, color="#f0d060", line_width=2, name="mesure_traits",
                                                         reset_camera=False, render=False, lighting=False)
        self._extras["mesure_texte"] = self.pl.add_point_labels(
            pointe[None, :] + 0.6 * n, [f"{L:.1f} cm"], font_size=16, text_color="#f0d060", shape=None,
            show_points=False, always_visible=True, name="mesure_texte", reset_camera=False, render=False)

    def _maj_extras(self):
        if self._lignes_iso is not None:
            verge = self.modele.reperes.get("surface_parametrique", self.modele.pieces["verge"])
            self._lignes_iso.points = verge.points
        if "axe" in self._extras:
            self.pl.remove_actor(self._extras["axe"], render=False)
            self._extras["axe"] = self.pl.add_mesh(self._ligne_axe(), color=COULEUR_AXE, line_width=3,
                                                   name="axe", reset_camera=False, render=False, lighting=False)
        if self.affichage.schema:
            for cle in [k for k in self._extras if k.startswith("schema_")]:
                self.pl.remove_actor(self._extras.pop(cle), render=False)
            self._ajouter_schema()
        if self.affichage.mesure and "regle_dorsale" in self.modele.reperes:
            for cle in [k for k in self._extras if k.startswith("mesure")]:
                self.pl.remove_actor(self._extras.pop(cle), render=False)
            self._ajouter_regle_dorsale(self.modele.reperes["regle_dorsale"])
        if self.affichage.objet:
            self._ajouter_objet()

    def _ajouter_schema(self):
        """Plans de référence et constructions du schéma, avec ses conventions graphiques :
        plans en rouge, axe longitudinal, axe du corps spongieux et constructions en bleu."""
        rp = self.modele.reperes if self.modele is not None else {}
        if not rp:
            return
        opts = dict(reset_camera=False, render=False, lighting=False)
        tracer = lambda pts, ferme=False: pv.lines_from_points(pts, close=ferme)  # noqa: E731
        plans = rp["plans"]
        self._extras["schema_plans"] = self.pl.add_mesh(
            pv.merge([tracer(X) for _, X in plans]), color=COULEUR_PLAN, line_width=3,
            name="schema_plans", **opts)
        self._extras["schema_couronne"] = self.pl.add_mesh(
            tracer(rp["couronne"]), color=COULEUR_CONSTRUCTION, line_width=2, name="schema_couronne", **opts)
        self._extras["schema_axes"] = self.pl.add_mesh(
            pv.merge([tracer(rp["axe"]), tracer(rp["axe_spongieux"])]), color=COULEUR_CONSTRUCTION,
            line_width=2, name="schema_axes", **opts)
        self._extras["schema_corps"] = self.pl.add_mesh(
            pv.merge([tracer(X) for X in rp["corps"]]), color=COULEUR_CONSTRUCTION, line_width=1.5,
            name="schema_corps", **opts)
        # étiquettes posées au-dessus du point dorsal de chaque plan
        pts, noms = [], []
        for nom, X in plans:
            centre = X[:-1].mean(axis=0)
            pts.append(X[0] + 0.35 * (X[0] - centre))
            noms.append(tr(nom))
        self._extras["schema_noms"] = self.pl.add_point_labels(
            np.array(pts), noms, font_size=12, text_color=COULEUR_PLAN, shape=None, show_points=False,
            always_visible=True, name="schema_noms", render=False)

    def _ligne_axe(self):
        ax = self.modele.axe
        s = np.linspace(0, ax.longueur, 200)
        C, *_ = ax.evaluer(s)
        return pv.lines_from_points(C)

    def _lignes_grille(self, piece):
        """Lignes isoparamétriques : une section sur `pas_sections`, un méridien sur `pas_meridiens`."""
        nt, nphi = piece.grille
        idx, *_ = topologie_grille(nt, nphi)
        lignes = []
        pas_s = max(1, int(self.affichage.pas_sections))
        pas_m = max(1, int(self.affichage.pas_meridiens))
        for i in range(pas_s, nt - 1, pas_s):           # sections (anneaux fermés)
            anneau = np.append(idx[i], idx[i, 0])
            lignes.append(np.concatenate([[len(anneau)], anneau]))
        for j in range(0, nphi, pas_m):                  # méridiens
            col = idx[:, j]
            lignes.append(np.concatenate([[len(col)], col]))
        return np.concatenate(lignes).astype(np.int64)

    # ------------------------------------------------------------------ réglages
    def appliquer_affichage(self, **changes):
        for k, v in changes.items():
            setattr(self.affichage, k, v)
        self._reconstruire_acteurs()
        self.pl.render()

    def appliquer_materiau(self, **changes):
        if "prereglage" in changes and changes["prereglage"] in MATERIAUX:
            for k, v in MATERIAUX[changes["prereglage"]].items():
                setattr(self.materiau, k, v)
        if changes.get("carnation"):
            # une palette fixe les couleurs de base ; la texture n'en garde que le grain
            cibles = peau.palettes().get(changes["carnation"], {})
            for zone, cle in (("peau_exterieure", "peau"), ("gland", "gland"), ("peau_scrotale", "scrotum")):
                if zone in cibles and cle not in changes:
                    changes[cle] = cibles[zone].lower()
        for k, v in changes.items():
            setattr(self.materiau, k, v)
        if self.modele is None:
            return
        if any(k in changes for k in ("pbr", "prereglage", "rendu_peau", "textures", "carnation")):
            self._reconstruire_acteurs()
        else:
            for nom, a in self.acteurs.items():
                self._appliquer_proprietes(a)
                if self._shader_peau_actif():
                    self._uniformes_peau(a)
                if self.affichage.couleurs == "Matériau":
                    self.maillages[nom].point_data["rgb"] = self._rgb_materiau(nom, self.modele.pieces[nom])
        self.pl.render()

    def appliquer_eclairage(self, rendre=True, **changes):
        for k, v in changes.items():
            setattr(self.eclairage, k, v)
        e = self.eclairage
        pl = self.pl
        pl.set_background(e.fond_bas, top=e.fond_haut)
        pl.remove_all_lights()
        if e.prereglage == "Kit VTK":
            pl.enable_lightkit()
            for lum in pl.renderer.lights:
                lum.intensity *= e.intensite
        else:
            for elev, azim, inten in self._lumieres(e):
                lum = pv.Light(light_type="camera light", intensity=inten * e.intensite)
                lum.set_direction_angle(elev, azim)
                pl.add_light(lum)
        self._effets(e)
        if self.acteurs:
            self._appliquer_shaders()       # le code d'éclairage dépend du nombre de lumières
        if rendre:
            pl.render()

    @staticmethod
    def _lumieres(e):
        """(élévation, azimut, intensité) des lumières attachées à la caméra."""
        if e.prereglage == "Face":
            return [(5, 0, 0.9), (60, 0, 0.25)]
        if e.prereglage == "Rasante":
            return [(e.elevation * 0.3, 80 if e.azimut >= 0 else -80, 1.0), (10, -40, 0.12)]
        if e.prereglage == "Contre-jour":
            return [(30, 160, 1.0), (10, -30, 0.35), (-20, 20, 0.15)]
        # Studio : principale réglable + débouchage + contre
        return [(e.elevation, e.azimut, 0.85), (-10, -60, 0.35), (35, 170, 0.45)]

    def _effets(self, e):
        pl = self.pl
        if e.occlusion != self._ssao_actif:
            try:
                if e.occlusion:
                    pl.enable_ssao(radius=1.5, bias=0.02, kernel_size=128)
                else:
                    pl.disable_ssao()
                self._ssao_actif = e.occlusion
            except Exception:
                e.occlusion = self._ssao_actif

    def alleger_rendu(self):
        """Pendant une rotation à la souris : l'occlusion ambiante (coûteuse) est suspendue."""
        if self._ssao_actif and not self._ssao_suspendu:
            try:
                self.pl.disable_ssao()
                self._ssao_suspendu = True
            except Exception:
                pass

    def retablir_rendu(self):
        if self._ssao_suspendu:
            self._ssao_suspendu = False
            try:
                self.pl.enable_ssao(radius=1.5, bias=0.02, kernel_size=128)
            except Exception:
                self._ssao_actif = False

    def redresser(self):
        """Horizon droit : la verticale Y du monde en haut de l'écran."""
        from .navigation import redresser
        cam = self.pl.camera
        cam.up = tuple(redresser(cam.position, cam.focal_point, cam.up))
        self.pl.render()

    # ------------------------------------------------------------------ référence
    def appliquer_reference(self, **changes):
        for k, v in changes.items():
            setattr(self.reference, k, v)
        r = self.reference
        pl = self.pl
        if self._ref_acteur is not None:
            pl.remove_actor(self._ref_acteur, render=False)
            self._ref_acteur = None
        if self._ref_fond:
            pl.remove_background_image()
            self._ref_fond = False
        if r.chemin and r.visible:
            if r.mode == "Arrière-plan":
                pl.add_background_image(r.chemin, as_global=False)
                self._ref_fond = True
            else:
                if self._ref_texture is None or self._ref_texture[0] != r.chemin:
                    self._ref_texture = (r.chemin, pv.read_texture(r.chemin))
                tex = self._ref_texture[1]
                dims = tex.dimensions
                self._ref_acteur = pl.add_mesh(self._plan_reference(dims[0], dims[1]), texture=tex,
                                               opacity=r.opacite, lighting=False, name="reference",
                                               reset_camera=False, render=False)
        pl.render()

    def _plan_reference(self, larg_px, haut_px):
        r = self.reference
        w = r.largeur
        h = w * haut_px / max(larg_px, 1)
        U, V, N = {
            "Profil": ((0, 0, 1), (0, 1, 0), (1, 0, 0)),     # vu depuis la droite du sujet
            "Face": ((1, 0, 0), (0, 1, 0), (0, 0, -1)),
            "Dessus": ((1, 0, 0), (0, 0, -1), (0, -1, 0)),
        }[r.orientation]
        U, V, N = (np.array(x, dtype=float) for x in (U, V, N))
        c, s = np.cos(np.radians(r.rotation)), np.sin(np.radians(r.rotation))
        U, V = c * U + s * V, -s * U + c * V
        centre = r.decalage_h * U + r.decalage_v * V + r.profondeur * N
        su = -1.0 if r.miroir else 1.0
        coins = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
        pts = np.array([centre + su * x * U + y * V for x, y in coins])
        plan = pv.PolyData(pts, faces=[4, 0, 1, 2, 3])
        plan.active_texture_coordinates = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        return plan

    # ------------------------------------------------------------------ caméra
    def vue(self, nom):
        from ..fichiers.images import VUES_STANDARD
        direction, haut = VUES_STANDARD[nom]
        self.pl.view_vector(direction, viewup=haut, render=False)
        self.pl.reset_camera(render=False)
        self.pl.camera.zoom(1.15)
        self.pl.render()

    GROS_PLANS = {"gland": "Gros plan : gland", "dessous_gland": "Gros plan : dessous du gland (frein, V)",
                  "meat": "Gros plan : méat", "scrotum": "Gros plan : scrotum"}

    def gros_plan(self, nom) -> bool:
        """Cadre une partie du modèle (gland, dessous du gland, méat, scrotum). Faux si la
        partie n'existe pas dans le modèle affiché."""
        if self.modele is None:
            return False
        P, poids = [], []
        cle = "poids_scrotum" if nom == "scrotum" else "poids_gland"
        for nom_p, piece in self.modele.pieces.items():
            a = piece.attributs
            if nom == "scrotum" and nom_p == "scrotum":
                P.append(piece.points)
            elif cle in a:
                sel = np.asarray(a[cle]) > 0.5
                if sel.any():
                    P.append(piece.points[sel])
                    if nom != "scrotum" and "axial" in a:
                        poids.append(np.asarray(a["axial"])[sel])
        if not P:
            return False
        X = np.concatenate(P)
        centre = X.mean(axis=0)
        rayon = float(np.linalg.norm(X - centre, axis=1).max())
        haut = np.array([0.0, 1.0, 0.0])
        if nom == "scrotum":
            direction = np.array([-0.25, -0.35, 1.0])
        else:
            ax = np.concatenate(poids) if poids else X[:, 2]
            pointe = X[ax >= np.quantile(ax, 0.97)].mean(axis=0)
            base = X[ax <= np.quantile(ax, 0.1)].mean(axis=0)
            t = pointe - base
            t /= max(np.linalg.norm(t), 1e-9)
            ventre = np.array([0.0, -1.0, 0.0]) - t * (-t[1])      # bas, orthogonal à l'axe du gland
            ventre /= max(np.linalg.norm(ventre), 1e-9)
            cote = np.cross(t, ventre)
            if nom == "gland":
                direction = t * 0.55 + cote * -0.75 + (-ventre) * 0.35
            elif nom == "dessous_gland":
                direction = ventre * 1.0 + t * 0.45
                haut = t
                centre = centre + t * rayon * 0.1
            else:                                                     # méat : face à la pointe
                direction = t + (-ventre) * 0.15
                centre = pointe
                rayon *= 0.6
        direction = direction / np.linalg.norm(direction)
        cam = self.pl.camera
        angle = math.radians(cam.view_angle)
        dist = rayon / math.tan(angle / 2) * (1.9 if nom in ("gland", "scrotum") else 1.3)
        cam.focal_point = tuple(centre)
        cam.position = tuple(centre + direction * dist)
        cam.up = tuple(haut)
        cam.parallel_scale = rayon * 1.15
        self.pl.reset_camera_clipping_range()
        self.pl.render()
        return True

    def projection_parallele(self, oui: bool):
        if oui:
            self.pl.enable_parallel_projection()
        else:
            self.pl.disable_parallel_projection()
        self.pl.render()

    # ------------------------------------------------------------------ état
    def exporter_etat(self) -> dict:
        from ..fichiers.images import etat_camera
        return {"affichage": asdict(self.affichage), "materiau": asdict(self.materiau),
                "eclairage": asdict(self.eclairage), "reference": asdict(self.reference),
                "camera": etat_camera(self.pl.camera)}

    def importer_etat(self, etat: dict):
        from ..fichiers.images import appliquer_camera

        def filtre(classe, d):
            noms = {f.name for f in fields(classe)}
            return {k: v for k, v in (d or {}).items() if k in noms}
        self.affichage = Affichage(**filtre(Affichage, etat.get("affichage")))
        self.materiau = Materiau(**filtre(Materiau, etat.get("materiau")))
        self.eclairage = Eclairage(**filtre(Eclairage, etat.get("eclairage")))
        ref = Reference(**filtre(Reference, etat.get("reference")))
        self._reconstruire_acteurs()
        self.appliquer_eclairage(rendre=False)
        self.reference = ref
        try:
            self.appliquer_reference()
        except Exception:
            self.reference.chemin = ""
        if etat.get("camera"):
            appliquer_camera(self.pl.camera, etat["camera"])
            self._camera_initialisee = True
        self.pl.render()
