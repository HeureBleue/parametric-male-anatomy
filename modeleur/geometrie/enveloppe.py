"""Enveloppe optionnelle commune à la racine, avec dégagement des contacts distaux."""
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .maillage import Piece, topologie_grille
from .fonctions import rampe
from .verge import SCROTUM


def _conge(verge, sac, base, centre, largeur):
    """Petit volume de raccord à partir des distances aux deux surfaces.

    La jonction déborde dans chacun des supports. Leurs détails hors de son
    voisinage sont donc conservés par l'union booléenne.
    """
    import pyvista as pv
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from manifold3d import Manifold, Mesh64

    pas = 0.10
    marge = 2.4 * largeur
    origine = np.minimum(base, centre) - marge
    taille = np.ceil((np.abs(centre - base) + 2 * marge) / pas).astype(int) + 1
    grille = pv.ImageData(dimensions=taille, spacing=(pas,)*3, origin=origine)

    def distance(piece):
        stencil = vtk.vtkPolyDataToImageStencil()
        stencil.SetInputData(pv.PolyData(piece.points, faces=piece.faces_vtk()))
        stencil.SetOutputOrigin(*origine)
        stencil.SetOutputSpacing(pas, pas, pas)
        stencil.SetOutputWholeExtent(grille.extent)
        masque = vtk.vtkImageStencilToImage()
        masque.SetInputConnection(stencil.GetOutputPort())
        masque.SetInsideValue(1)
        masque.SetOutsideValue(0)
        masque.SetOutputScalarTypeToUnsignedChar()
        masque.Update()
        dedans = vtk_to_numpy(masque.GetOutput().GetPointData().GetScalars()).reshape(taille, order="F")
        return pas * gaussian_filter(distance_transform_edt(1 - dedans) - distance_transform_edt(dedans), 1)

    dv, ds = distance(verge), distance(sac)
    # Capsule interne entre les supports, utile si le sac est très abaissé.
    xyz = np.ogrid[tuple(slice(0, int(n)) for n in taille)]
    coord = [origine[i] + pas * xyz[i] - base[i] for i in range(3)]
    axe = centre - base
    u = np.clip(sum(c * d for c, d in zip(coord, axe)) / max(axe @ axe, 1e-9), 0, 1)
    capsule = np.sqrt(sum((c-u*d)**2 for c, d in zip(coord, axe))) - largeur * 0.72

    def union(a, b):
        k = 1.4 * largeur
        return np.minimum(a, b) - 0.25 * k * np.maximum(1 - np.abs(a-b)/k, 0)**2

    champ = union(union(ds + 0.14, dv + 0.14), capsule)
    # Limiter l'ajout à la racine. La fermeture est enfouie dans les supports.
    champ = np.maximum(champ, capsule - 0.9 * largeur)
    grille["distance"] = champ.ravel(order="F")
    col = grille.contour([0.0], method="flying_edges").triangulate()
    faces = col.regular_faces[:, ::-1].astype(np.uint64)
    props = np.zeros((col.n_points, 14))
    props[:, :3] = col.points
    props[:, 10] = SCROTUM
    ecart = map_coordinates(dv - ds, ((col.points - origine) / pas).T, order=1)
    props[:, 11] = np.clip(0.5 + ecart / (1.4 * largeur), 0, 1)
    return Manifold(Mesh64(props, faces))


def raccorder(verge, sac, axe, longueur_racine):
    # Import local pour que le mode classique puisse fonctionner indépendamment.
    from manifold3d import Manifold, Mesh64

    nt, nphi = verge.grille
    idx = topologie_grille(nt, nphi)[0]
    axial = verge.attributs["axial"]
    anneau = int(np.argmin(abs(np.median(axial[idx], axis=1) - longueur_racine)))
    anneau = int(np.clip(anneau, 2, nt - 3))
    noms = ("axial", "angle", "rayon", "poids_gland", "veine", "muqueuse", "pli", "region", "avant_sillon")
    absents = {"avant_sillon": 99.0}                # valeur d'un attribut absent (scrotum : loin du sillon)

    def solide(piece, scrotal):
        n = piece.nb_sommets
        valeurs = [piece.attributs.get(k, np.full(n, absents.get(k, 0.0))) for k in noms]
        if scrotal:
            loc = piece.points - piece.points.mean(axis=0)
            uv = np.column_stack((np.arctan2(loc[:, 0], loc[:, 2]) / (2*np.pi) % 1,
                                  0.5 + np.arcsin(np.clip(loc[:, 1] / np.maximum(
                                      np.linalg.norm(loc, axis=1), 1e-9), -1, 1)) / np.pi))
        else:
            uv = np.empty((n, 2))
            uv[idx.ravel()] = piece.uv.reshape(nt, nphi + 1, 2)[:, :-1].reshape(-1, 2)
        prop = np.column_stack((piece.points, *valeurs, np.full(n, float(scrotal)), uv))
        return Manifold(Mesh64(prop, piece.tous_triangles().astype(np.uint64)))

    # Le volume de dégagement suit exclusivement la partie mobile de la verge.
    # Un léger jeu évite de souder au sac un gland qui vient simplement se poser dessus.
    premier = idx[anneau, 0]
    jeu = -0.20 + 0.245 * rampe(axial[premier:], longueur_racine, longueur_racine + 1.2)
    points = verge.points[premier:] + jeu[:, None] * verge.normales[premier:]
    bord = np.arange(nphi)
    cap = np.column_stack((np.full(nphi, len(points)), np.roll(bord, -1), bord))
    tri = verge.tous_triangles()
    distal = tri[(tri >= premier).all(axis=1)] - premier
    sommets = np.vstack((points, points[:nphi].mean(axis=0)))
    prop = np.zeros((len(sommets), 3 + len(noms) + 3))
    prop[:, :3] = sommets
    prop[:, 10:12] = [SCROTUM, 1.0]
    degagement = Manifold(Mesh64(prop,
                                 np.vstack((distal, cap)).astype(np.uint64)))

    # Un col souple garde le raccord même si le réglage de hauteur éloigne le sac.
    base = axe.evaluer(np.array([0.45 * longueur_racine]))[0][0]
    centre = (sac.points.max(axis=0) + sac.points.min(axis=0)) / 2
    largeur = min(np.ptp(sac.points[:, 0]) * 0.18, verge.attributs["rayon"][premier] * 0.8)
    col = _conge(verge, sac, base, centre, max(0.25, largeur))
    resultat = solide(verge, False) + ((solide(sac, True) + col) - degagement)
    if resultat.is_empty() or resultat.genus() != 0 or len(resultat.decompose()) != 1:
        raise ValueError("Le raccord ne forme pas une enveloppe simple avec ces réglages.")
    mesh = resultat.to_mesh64()
    prop = np.asarray(mesh.vert_properties)
    faces_uv = np.asarray(mesh.tri_verts, dtype=np.int64)
    # Les coutures de propriétés ont plusieurs entrées dans le tableau, mais un seul
    # sommet géométrique. Conserver leurs indices distincts pour les textures OBJ.
    parent = np.arange(len(prop))
    parent[mesh.merge_from_vert] = mesh.merge_to_vert
    while np.any(parent != parent[parent]):
        parent = parent[parent]
    garder, inv = np.unique(parent, return_inverse=True)
    faces = inv[faces_uv]
    pts = prop[garder, :3].copy()
    att = {k: prop[garder, 3+i].copy() for i, k in enumerate(noms)}
    att["region"] = np.rint(att["region"]).astype(np.int8)
    poids = prop[garder, 3+len(noms)].copy()
    # Lisser seulement les anneaux qui traversent la jonction entre les matériaux.
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    adj = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(pts), len(pts)))
    moyenne = sparse.diags(1 / np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1)) @ adj
    for _ in range(5):
        poids = (poids + moyenne @ poids) / 2
        influence = 2 * poids * (1 - poids)
        pts += influence[:, None] * (moyenne @ pts - pts)
    att["poids_scrotum"] = poids
    uv = prop[:, -2:].copy()
    couture = np.ptp(uv[faces_uv, 0], axis=1) > 0.5
    faces_uv = faces_uv.copy()
    indices = faces_uv[couture]
    faces_uv[couture] = np.where(uv[indices, 0] < 0.5, indices + len(uv), indices)
    uv = np.vstack((uv, uv + [1.0, 0.0]))
    vide = np.empty((0, 4), dtype=np.int64)
    enveloppe = Piece("peau_continue", pts, vide, faces, attributs=att,
                      uv=uv, quads_uv=vide, triangles_uv=faces_uv)
    enveloppe.calculer_normales()
    return enveloppe
