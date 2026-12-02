"""Sauvegarde et chargement des paramètres au format JSON.

Structure d'un fichier :
    {
      "format": "modeleur3d-parametres",
      "version": 1,
      "application": "1.0.0",
      "date": "2026-12-01T12:00:00",
      "parametres": { "tige": {...}, "gland": {...}, ... },
      "scene": { ... },         # facultatif : affichage, matériau, éclairage, caméra, référence
      "modele": {               # facultatif : défauts propres au modèle et sections verrouillées
        "defauts": { "axe": {"longueur_proximale": 4.5}, ... },
        "verrous": ["A · Axe longitudinal et flexions", ...]
      }
    }
À la lecture, « modele » est rendu dans l'état de scène (clé « modele »).
Un fichier qui ne contient que le dictionnaire des groupes est aussi accepté.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .. import __version__
from ..i18n import tr
from ..parametres import GROUPES, VERSION_FORMAT, Parametres, migrer_format_1, migrer_format_2

FORMAT = "modeleur3d-parametres"


def vers_json(params: Parametres, scene: dict | None = None, modele: dict | None = None) -> dict:
    d = {
        "format": FORMAT,
        "version": VERSION_FORMAT,
        "application": __version__,
        "date": datetime.now().isoformat(timespec="seconds"),
        "parametres": params.vers_dict(),
    }
    if scene:
        d["scene"] = scene
    if modele and (modele.get("defauts") or modele.get("verrous")):
        d["modele"] = modele
    return d


def enregistrer(chemin, params: Parametres, scene: dict | None = None, modele: dict | None = None) -> None:
    """Écrit le fichier de façon atomique (fichier temporaire puis renommage)."""
    chemin = Path(chemin)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    tmp.write_text(json.dumps(vers_json(params, scene, modele), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(chemin)


def depuis_json(donnees: dict) -> tuple[Parametres, dict, list[str]]:
    remarques = []
    if not isinstance(donnees, dict):
        raise ValueError(tr("Le fichier ne contient pas un objet JSON."))
    if "parametres" in donnees:
        if donnees.get("format") not in (None, FORMAT):
            remarques.append(tr("Format inattendu : {f}", f=repr(donnees.get("format"))))
        v = donnees.get("version", VERSION_FORMAT)
        if isinstance(v, int) and v > VERSION_FORMAT:
            remarques.append(tr("Fichier écrit par une version plus récente (format {v}).", v=v))
        groupes, scene = donnees["parametres"], dict(donnees.get("scene") or {})
        if isinstance(donnees.get("modele"), dict):
            scene["modele"] = donnees["modele"]
    elif any(k in GROUPES or k == "tige" for k in donnees):
        groupes, scene = donnees, {}
    else:
        raise ValueError(tr("Aucun paramètre reconnu dans ce fichier."))
    version = donnees.get("version", VERSION_FORMAT) if "parametres" in donnees else VERSION_FORMAT
    if (isinstance(version, int) and version < 2) or "tige" in (groupes or {}):
        groupes, rq = migrer_format_1(groupes)
        remarques += rq
    groupes, rq = migrer_format_2(groupes)
    remarques += rq
    params, rq = Parametres.depuis_dict(groupes)
    return params, scene, remarques + rq


def charger(chemin) -> tuple[Parametres, dict, list[str]]:
    """Lit un fichier ; renvoie (paramètres, état de scène, remarques)."""
    texte = Path(chemin).read_text(encoding="utf-8")
    return depuis_json(json.loads(texte))
