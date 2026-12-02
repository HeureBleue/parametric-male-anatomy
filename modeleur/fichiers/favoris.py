"""Favoris : modèles enregistrés par l'utilisateur, avec un nom et une vignette.

Un favori occupe deux fichiers dans le dossier des favoris :

* ``fav_<horodatage>.json`` : le format habituel des paramètres (il s'ouvre aussi par
  Fichier › Ouvrir), plus le nom affiché, la couleur de peau (matériau) et quelques mesures ;
* ``fav_<horodatage>.png`` : la vignette (vue 3D au moment de l'enregistrement).

Le nom est stocké dans le JSON : renommer ne touche pas aux noms de fichiers, et n'importe
quel nom est permis (accents, barres obliques…).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import parametres_json

# mesures gardées avec le favori (affichées dans la liste)
MESURES = ("Longueur à la règle (pubis → pointe)", "Longueur os pressé (règle enfoncée jusqu'à l'os)",
           "Circonférence plan intermédiaire", "Volume de la tige et du gland")
TAILLE_VIGNETTE = 192


@dataclass
class Favori:
    chemin: Path
    nom: str
    date: str = ""
    mesures: dict = field(default_factory=dict)

    @property
    def vignette(self) -> Path:
        return self.chemin.with_suffix(".png")


def lister(dossier) -> list[Favori]:
    """Favoris du dossier, du plus récent au plus ancien. Les fichiers illisibles sont ignorés."""
    dossier = Path(dossier)
    if not dossier.is_dir():
        return []
    favoris = []
    for f in dossier.glob("fav_*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            favoris.append(Favori(f, str(d.get("nom") or f.stem), str(d.get("date", "")), dict(d.get("mesures") or {})))
        except (OSError, ValueError):
            continue
    favoris.sort(key=lambda x: (x.date, x.chemin.stem[-22:]), reverse=True)   # horodatage en fin de nom
    return favoris


PRENOMS_FRANCAIS = (
    "Adrien", "Alexandre", "Antoine", "Arthur", "Aurélien", "Baptiste", "Basile", "Benjamin", "Bastien",
    "Camille", "Clément", "Cyril", "Damien", "David", "Denis", "Dimitri", "Édouard", "Élie", "Émile",
    "Étienne", "Fabien", "Félix", "Florian", "Franck", "Gabriel", "Gaspard", "Grégoire", "Guillaume",
    "Hugo", "Ilyes", "Jules", "Julien", "Karim", "Kevin", "Léo", "Léon", "Lucas", "Louis", "Malik",
    "Marc", "Marius", "Martin", "Mathis", "Maxime", "Mehdi", "Nathan", "Nicolas", "Noé", "Olivier",
    "Oscar", "Pablo", "Paul", "Pierre", "Quentin", "Raphaël", "Rémi", "Romain", "Samuel", "Sacha",
    "Simon", "Stéphane", "Théo", "Thomas", "Timothée", "Tristan", "Valentin", "Victor", "Vincent",
    "Xavier", "Yanis", "Yann", "Youssef", "Zacharie",
)
PRENOMS_ANGLAIS = (
    "Aaron", "Adam", "Aiden", "Andrew", "Austin", "Ben", "Blake", "Brandon", "Brian", "Caleb", "Carter",
    "Charlie", "Chris", "Connor", "Daniel", "Dylan", "Eli", "Ethan", "Evan", "Finn", "George", "Grant",
    "Harry", "Henry", "Isaac", "Jack", "Jacob", "James", "Jason", "Jayden", "Jordan", "Josh", "Kyle",
    "Liam", "Logan", "Luke", "Mason", "Matthew", "Michael", "Miles", "Noah", "Oliver", "Owen", "Patrick",
    "Peter", "Riley", "Ryan", "Sam", "Scott", "Sean", "Owen", "Tyler", "Wesley", "William", "Wyatt",
)
PRENOMS = tuple(dict.fromkeys(PRENOMS_FRANCAIS + PRENOMS_ANGLAIS))    # sans doublon


def nom_aleatoire(dossier, rng=None) -> str:
    """Prénom masculin tiré au hasard, pas encore pris dans le dossier (sinon suivi d'un numéro)."""
    import random
    rng = rng or random.Random()
    noms = {f.nom for f in lister(dossier)}
    libres = [n for n in PRENOMS if n not in noms]
    if libres:
        return rng.choice(libres)
    base = rng.choice(PRENOMS)
    k = 2
    while f"{base} {k}" in noms:
        k += 1
    return f"{base} {k}"


def _slug(nom: str) -> str:
    import re
    import unicodedata
    t = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")[:40]


def nom_libre(dossier, base="Favori") -> str:
    noms = {f.nom for f in lister(dossier)}
    k = 1
    while f"{base} {k}" in noms:
        k += 1
    return f"{base} {k}"


def _ecrire(chemin: Path, donnees: dict):
    tmp = chemin.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(donnees, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(chemin)


def _donnees(nom, params, materiau, mesures, modele=None) -> dict:
    d = parametres_json.vers_json(params, {"materiau": dict(materiau)} if materiau else None, modele)
    d["nom"] = nom
    d["mesures"] = {k: float(mesures[k]) for k in MESURES if k in (mesures or {})}
    return d


def _vignette(image, chemin: Path):
    """Recadre l'image (h, l, 3|4) au carré autour du centre et l'enregistre en PNG."""
    if image is None:
        return
    from PIL import Image
    img = np.asarray(image)
    h, w = img.shape[:2]
    c = min(h, w)
    y0, x0 = (h - c) // 2, (w - c) // 2
    Image.fromarray(img[y0:y0 + c, x0:x0 + c]).resize((TAILLE_VIGNETTE, TAILLE_VIGNETTE),
                                                      Image.LANCZOS).save(chemin)


def ajouter(dossier, nom, params, materiau=None, mesures=None, image=None, modele=None) -> Favori:
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    slug = _slug(nom)
    base = "fav_" + (slug + "_" if slug else "") + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    chemin = dossier / f"{base}.json"
    d = _donnees(nom, params, materiau, mesures, modele)
    _ecrire(chemin, d)
    fav = Favori(chemin, nom, d["date"], d["mesures"])
    _vignette(image, fav.vignette)
    return fav


def remplacer(fav: Favori, params, materiau=None, mesures=None, image=None, modele=None) -> Favori:
    """Met à jour le contenu d'un favori (même nom, même fichier)."""
    d = _donnees(fav.nom, params, materiau, mesures, modele)
    _ecrire(fav.chemin, d)
    _vignette(image, fav.vignette)
    return Favori(fav.chemin, fav.nom, d["date"], d["mesures"])


def renommer(fav: Favori, nom: str) -> Favori:
    d = json.loads(fav.chemin.read_text(encoding="utf-8"))
    d["nom"] = nom
    _ecrire(fav.chemin, d)
    return Favori(fav.chemin, nom, fav.date, fav.mesures)


def supprimer(fav: Favori):
    """Efface les fichiers du favori (JSON et vignette)."""
    fav.chemin.unlink(missing_ok=True)
    fav.vignette.unlink(missing_ok=True)


def charger(fav: Favori, avec_modele=False):
    """→ (paramètres, matériau (dict ou None), remarques) ; avec `avec_modele`, en plus l'état
    du modèle (défauts propres et verrous, dict éventuellement vide)."""
    params, scene, remarques = parametres_json.charger(fav.chemin)
    if avec_modele:
        return params, (scene or {}).get("materiau"), remarques, (scene or {}).get("modele") or {}
    return params, (scene or {}).get("materiau"), remarques
