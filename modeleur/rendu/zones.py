"""Zones de couleur de la peau : masques par sommet et mélange des couleurs.

Les zones et les emplacements de couleur sont décrits dans donnees/zones_couleur.json ; ce
module n'en connaît que les *types* de calcul. Chaque zone donne, pour chaque sommet, une
distance signée d (cm, > 0 dedans) à son bord ; le masque vaut

    m = lisse(½ + d / l),   l = l_min + (l_max − l_min)·(1 − netteté)²

où lisse est le raccord C¹ 3t² − 2t³ : netteté 0 → long dégradé (l_max), netteté 1 → coupure
franche (l_min, de l'ordre du pas du maillage). Les zones sont peintes de bas en haut, chacune
par-dessus les précédentes, dans la couleur de l'emplacement qui lui est attribué.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import donnees
from ..geometrie import verge as V

INFINI = 1e3


# --------------------------------------------------------------------------- données
@lru_cache(maxsize=1)
def definition() -> dict:
    """Contenu de donnees/zones_couleur.json (lu une fois)."""
    return donnees.lire_json("zones_couleur.json")


def zones() -> list[dict]:
    return definition()["zones"]


def ids() -> list[str]:
    return [z["id"] for z in zones()]


def zone(zid: str) -> dict:
    return next(z for z in zones() if z["id"] == zid)


def emplacements_de_base() -> list[dict]:
    return definition()["emplacements"]


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _en_hex(rgb) -> str:
    r, g, b = (int(round(float(np.clip(v, 0, 255)))) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def nombre_emplacements(mt) -> int:
    champs = sum(1 for e in emplacements_de_base() if "champ" in e)
    return champs + len(mt.emplacements_sup)


def couleur_emplacement(mt, k: int) -> str:
    """Couleur (#rrggbb) de l'emplacement k (numéroté à partir de 1). Un emplacement
    supplémentaire laissé vide prend sa couleur dérivée (« derive » dans les données)."""
    base = emplacements_de_base()
    if k <= len(base) and "champ" in base[k - 1]:
        return getattr(mt, base[k - 1]["champ"])
    champs = sum(1 for e in base if "champ" in e)
    i = k - champs - 1
    c = mt.emplacements_sup[i] if 0 <= i < len(mt.emplacements_sup) else ""
    if c:
        return c
    der = base[k - 1].get("derive") if k <= len(base) else None
    if der:
        return _en_hex(_hex(couleur_emplacement(mt, int(der["de"]))) * np.asarray(der["facteur"], float))
    return couleur_emplacement(mt, 1)


def emplacement_auto(mt, k: int) -> bool:
    """Vrai si l'emplacement k suit sa couleur dérivée (pas de couleur choisie)."""
    base = emplacements_de_base()
    champs = sum(1 for e in base if "champ" in e)
    i = k - champs - 1
    return k > champs and (i >= len(mt.emplacements_sup) or not mt.emplacements_sup[i]) \
        and k <= len(base) and "derive" in base[k - 1]


def nom_emplacement(k: int) -> str:
    """Libellé source (français) : « Couleur de peau n°k », plus le rôle des premiers."""
    base = emplacements_de_base()
    return base[k - 1]["nom"] if k <= len(base) else ""


def emplacements_sup_par_defaut() -> list[str]:
    """Emplacements supplémentaires d'un nouveau matériau : ceux des données, en couleur dérivée."""
    return ["" for e in emplacements_de_base() if "champ" not in e]


def emplacement_de(mt, zid: str) -> int:
    """Emplacement de la zone (0 : couleur de ce qu'elle recouvre, la zone ne change rien)."""
    k = int(mt.zones.get(zid, zone(zid)["emplacement"]))
    k = k if 0 <= k <= nombre_emplacements(mt) else 0
    return max(k, 1) if zone(zid)["type"] == "partout" else k     # la zone de fond a une couleur


def nettete_de(mt, zid: str) -> float:
    return float(np.clip(mt.nettete.get(zid, zone(zid)["nettete"]), 0.0, 1.0))


# --------------------------------------------------------------------------- masques
def largeur_degrade(nettete: float) -> float:
    d = definition()
    return d["degrade_min"] + (d["degrade_max"] - d["degrade_min"]) * (1.0 - nettete) ** 2


def masque_depuis_distance(d, nettete) -> np.ndarray:
    t = np.clip(0.5 + np.asarray(d, float) / largeur_degrade(nettete), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ventral(att, n):
    """Arc (cm) depuis le méridien ventral de la tige (φ = π)."""
    ang = att.get("angle", np.zeros(n))
    ecart = np.abs((ang - np.pi + np.pi) % (2 * np.pi) - np.pi)
    return att.get("rayon", np.ones(n)) * ecart


def distance(z: dict, nom: str, piece, lisser=None) -> np.ndarray:
    """Distance signée (cm) au bord de la zone z, > 0 dedans."""
    n = piece.nb_sommets
    att = piece.attributs
    reg = att.get("region", np.full(n, V.SCROTUM if nom == "scrotum" else V.TIGE))
    scrotal = (reg == V.SCROTUM)
    t = z["type"]
    if t == "partout":
        return np.full(n, INFINI)
    if t == "axial_min":
        d = att.get("axial", np.full(n, INFINI)) - z["debut"]
        return np.where(scrotal, -INFINI, d)
    if t == "bande_sillon":
        a = att.get("avant_sillon")
        if a is None:
            return np.full(n, -INFINI)
        d = np.minimum(a, z["largeur"] - a)
        return np.where(scrotal | (reg == V.PREPUCE) | (reg == V.SOCLE), -INFINI, d)
    if t == "raphe":
        lat = np.where(scrotal, np.abs(piece.points[:, 0]), _ventral(att, n))
        d = 0.5 * z["largeur"] - lat
        sur_tige = np.isin(reg, (V.RACCORD, V.TIGE)) | scrotal
        return np.where(sur_tige, d, -INFINI)
    if t == "frein":
        a = att.get("avant_sillon")
        if a is None:
            return np.full(n, -INFINI)
        d = np.minimum(0.5 * z["largeur"] - _ventral(att, n), np.minimum(a + z["longueur"], 0.3 - a))
        return np.where(np.isin(reg, (V.SILLON, V.COURONNE, V.GLAND, V.MEAT)), d, -INFINI)
    if t == "attribut":
        v = att.get(z["attribut"])
        if v is None:
            return np.full(n, -INFINI)
        return (np.clip(v, 0.0, 1.0) - 0.5) * z["echelle"]
    if t == "scrotum":
        if nom == "scrotum":
            return np.full(n, INFINI)
        v = att.get("poids_scrotum")
        return np.full(n, -INFINI) if v is None else (np.clip(v, 0.0, 1.0) - 0.5) * z["echelle"]
    if t == "regions":
        dedans = np.isin(reg, [getattr(V, r) for r in z["regions"]]).astype(float)
        if lisser is not None:                  # zones lissées : pas de marches de la grille
            dedans = lisser(dedans)
        return (dedans - 0.5) * 0.6
    raise ValueError(f"type de zone inconnu : {t}")


def masques(nom: str, piece, mt, lisser=None, force=True) -> dict[str, np.ndarray]:
    """Masque (0–1) de chaque zone, « dans » appliqué, force comprise (sauf force=False)."""
    out = {}
    for z in zones():
        m = masque_depuis_distance(distance(z, nom, piece, lisser), nettete_de(mt, z["id"]))
        if z.get("dans"):
            m = m * out[z["dans"]]
        if force and z.get("force"):
            m = m * float(np.clip(getattr(mt, z["force"]), 0.0, 1.0))
        out[z["id"]] = m
    return out


def melanger(nom: str, piece, mt, lisser=None, couleur=None):
    """Couleur de base (n, 3) des sommets : zones peintes de bas en haut. `couleur(zid)` remplace
    la couleur de l'emplacement (affichage des zones). Renvoie (couleurs, masques)."""
    n = piece.nb_sommets
    ms = masques(nom, piece, mt, lisser, force=couleur is None)
    c = np.zeros((n, 3))
    for z in zones():
        k = emplacement_de(mt, z["id"])
        if couleur is None and k == 0:
            continue                             # couleur de ce que la zone recouvre
        col = _hex(couleur(z["id"]) if couleur else couleur_emplacement(mt, k))
        m = ms[z["id"]][:, None]
        c = (1.0 - m) * c + m * col
    return c, ms


SURLIGNAGE = np.array([255.0, 214.0, 0.0])


def apercu(nom, piece, mt, lisser=None, fausses_couleurs=True, survol=None, base=None) -> np.ndarray:
    """Couleurs (uint8) de l'onglet Couleurs : zones en fausses couleurs (couleur « repere » de
    chaque zone, mêmes dégradés que le rendu), ou `base` ; la zone `survol` est surlignée."""
    if fausses_couleurs or base is None:
        c, ms = melanger(nom, piece, mt, lisser, couleur=lambda zid: zone(zid)["repere"])
    else:
        c, ms = np.asarray(base, float), masques(nom, piece, mt, lisser, force=False)
    if survol in ms:
        m = ms[survol][:, None]
        c = (1.0 - 0.45 * (1.0 - m)) * c if fausses_couleurs else c        # le reste s'efface
        c = (1.0 - 0.75 * m) * c + 0.75 * m * SURLIGNAGE
    return np.clip(np.round(c), 0, 255).astype(np.uint8)
