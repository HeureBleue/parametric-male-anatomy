"""Export d'images : vues PNG et cartes de référence (profondeur, normales, masque).

Les cartes sont rendues hors écran dans une scène « propre » (le modèle seul, sans
arêtes, image de référence ni repères) avec exactement la caméra de la vue courante.

Conventions :
    profondeur : blanc = proche, noir = loin ou fond ; normalisée sur le modèle visible.
                 Une version 16 bits est aussi écrite pour garder toute la précision.
    normales   : repère caméra, R = droite, V = haut, B = vers la caméra ; fond (128, 128, 255).
    masque     : blanc = modèle, noir = fond.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

VUES_STANDARD = {
    # nom : (direction de la caméra depuis le point visé, vecteur haut)
    "face": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "profil_droit": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "profil_gauche": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "trois_quarts": ((-0.75, 0.3, 0.85), (0.0, 1.0, 0.0)),
    "dessus": ((0.0, 1.0, 0.15), (0.0, 0.0, -1.0)),
    "dessous": ((0.0, -1.0, 0.35), (0.0, 0.0, 1.0)),
    "trois_quarts_gauche": ((0.75, 0.3, 0.85), (0.0, 1.0, 0.0)),
    "contre_plongee": ((-0.45, -0.6, 0.85), (0.0, 1.0, 0.0)),
    "plongee": ((-0.35, 0.8, 0.6), (0.0, 1.0, 0.0)),
    "arriere_trois_quarts": ((-0.95, 0.25, -0.35), (0.0, 1.0, 0.0)),
}


def etat_camera(camera) -> dict:
    return {
        "position": list(camera.position),
        "point_vise": list(camera.focal_point),
        "haut": list(camera.up),
        "angle_vue": float(camera.view_angle),
        "parallele": bool(camera.parallel_projection),
        "echelle_parallele": float(camera.parallel_scale),
    }


def appliquer_camera(camera, etat: dict) -> None:
    camera.position = etat["position"]
    camera.focal_point = etat["point_vise"]
    camera.up = etat["haut"]
    camera.view_angle = etat.get("angle_vue", 30.0)
    camera.parallel_projection = etat.get("parallele", False)
    camera.parallel_scale = etat.get("echelle_parallele", 10.0)


def _polydata(piece):
    m = pv.PolyData(piece.points, faces=piece.faces_vtk())
    m.point_data["Normals"] = piece.normales
    m.point_data.active_normals_name = "Normals"
    return m


def rendre_cartes(modele, camera_etat: dict, taille, dossier, prefixe,
                  profondeur=True, normales=True, masque=True) -> list[Path]:
    """Rend les cartes demandées ; renvoie la liste des fichiers écrits."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    ecrits = []
    largeur, hauteur = int(taille[0]), int(taille[1])

    def plotter():
        pl = pv.Plotter(off_screen=True, window_size=(largeur, hauteur))
        appliquer_camera(pl.camera, camera_etat)
        return pl

    if profondeur or masque:
        pl = plotter()
        pl.set_background("black")
        for piece in modele.pieces.values():
            pl.add_mesh(_polydata(piece), color="white", lighting=False)
        appliquer_camera(pl.camera, camera_etat)
        pl.show(auto_close=False, interactive=False)
        z = np.asarray(pl.get_image_depth(fill_value=np.nan, reset_camera_clipping_range=True))
        pl.close()
        valide = np.isfinite(z)
        if masque:
            chemin = dossier / f"{prefixe}_masque.png"
            Image.fromarray((valide * 255).astype(np.uint8)).save(chemin)
            ecrits.append(chemin)
        if profondeur and valide.any():
            d = -z[valide]                      # distances positives devant la caméra
            dmin, dmax = float(d.min()), float(d.max())
            prox = np.zeros(z.shape)
            prox[valide] = 1.0 - (d - dmin) / max(dmax - dmin, 1e-9)
            prox[valide] = 0.08 + 0.92 * prox[valide]   # le point le plus lointain reste distinct du fond
            chemin = dossier / f"{prefixe}_profondeur.png"
            Image.fromarray(np.round(prox * 255).astype(np.uint8)).save(chemin)
            chemin16 = dossier / f"{prefixe}_profondeur_16bits.png"
            Image.fromarray(np.round(prox * 65535).astype(np.uint16)).save(chemin16)
            ecrits += [chemin, chemin16]

    if normales:
        pl = plotter()
        pl.set_background((128 / 255, 128 / 255, 1.0))
        pos = np.array(camera_etat["position"])
        vise = np.array(camera_etat["point_vise"])
        avant = vise - pos
        avant /= np.linalg.norm(avant)
        haut = np.array(camera_etat["haut"], dtype=float)
        haut -= avant * (haut @ avant)
        haut /= np.linalg.norm(haut)
        droite = np.cross(avant, haut)
        for piece in modele.pieces.values():
            m = _polydata(piece)
            n = piece.normales
            cam = np.stack([n @ droite, n @ haut, -(n @ avant)], axis=-1)
            m.point_data["rgb"] = np.clip(np.round((cam * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
            pl.add_mesh(m, scalars="rgb", rgb=True, lighting=False)
        appliquer_camera(pl.camera, camera_etat)
        chemin = dossier / f"{prefixe}_normales.png"
        pl.screenshot(str(chemin))
        pl.close()
        ecrits.append(chemin)
    return ecrits
