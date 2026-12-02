"""Export des maillages : OBJ (quadrangles, normales, UV, un groupe par pièce) et STL binaire.

Les écritures sont faites avec NumPy (formatage par blocs) : quelques dizaines de
millisecondes pour ~100 000 sommets. Le modèle est en centimètres ; `echelle` permet
d'écrire en millimètres (échelle 10), unité implicite de la plupart des trancheurs 3D.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from .. import __version__


def _bloc(fichier, tableau, fmt):
    if len(tableau):
        np.savetxt(fichier, tableau, fmt=fmt)


def exporter_obj(chemin, pieces, echelle=1.0, normales=True, uv=True) -> dict:
    """Écrit un OBJ texte. Les pièces deviennent des groupes « o / g » distincts.

    Renvoie un petit bilan (sommets, faces).
    """
    chemin = Path(chemin)
    buf = io.StringIO()
    buf.write(f"# Modeleur anatomique 3D {__version__}\n# unités : {'cm' if echelle == 1 else f'cm × {echelle:g}'}\n")
    nv = nvt = nvn = 0
    total_f = 0
    for piece in pieces:
        P = piece.points * echelle
        buf.write(f"o {piece.nom}\ng {piece.nom}\n")
        _bloc(buf, P, "v %.6f %.6f %.6f")
        avec_n = normales and piece.normales is not None
        avec_uv = uv and piece.uv is not None
        if avec_uv:
            _bloc(buf, piece.uv, "vt %.6f %.6f")
        if avec_n:
            _bloc(buf, piece.normales, "vn %.5f %.5f %.5f")
        buf.write("s 1\n")
        for faces, faces_uv in ((piece.triangles, piece.triangles_uv), (piece.quads, piece.quads_uv)):
            if len(faces) == 0:
                continue
            k = faces.shape[1]
            v = faces + 1 + nv
            if avec_uv and avec_n:
                cols = np.stack([v, faces_uv + 1 + nvt, faces + 1 + nvn], axis=-1).reshape(len(faces), -1)
                fmt = "f " + " ".join(["%d/%d/%d"] * k)
            elif avec_n:
                cols = np.stack([v, faces + 1 + nvn], axis=-1).reshape(len(faces), -1)
                fmt = "f " + " ".join(["%d//%d"] * k)
            elif avec_uv:
                cols = np.stack([v, faces_uv + 1 + nvt], axis=-1).reshape(len(faces), -1)
                fmt = "f " + " ".join(["%d/%d"] * k)
            else:
                cols, fmt = v, "f " + " ".join(["%d"] * k)
            _bloc(buf, cols, fmt)
            total_f += len(faces)
        nv += len(P)
        nvt += len(piece.uv) if avec_uv else 0
        nvn += len(P) if avec_n else 0
    chemin.write_text(buf.getvalue(), encoding="utf-8")
    return {"sommets": nv, "faces": total_f}


def exporter_stl(chemin, pieces, echelle=1.0) -> dict:
    """Écrit un STL binaire (triangles ; normales de facettes recalculées)."""
    tris = []
    for piece in pieces:
        P = piece.points * echelle
        t = piece.tous_triangles()
        tris.append(P[t])
    T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(T), dtype=dt)
    data["n"] = n
    data["v"] = T
    entete = f"Modeleur anatomique 3D {__version__} - unites cm x {echelle:g}".encode("ascii")[:80].ljust(80, b" ")
    with open(chemin, "wb") as f:
        f.write(entete)
        f.write(np.uint32(len(T)).tobytes())
        f.write(data.tobytes())
    return {"triangles": len(T)}
