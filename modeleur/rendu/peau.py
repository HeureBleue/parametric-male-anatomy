"""Rendu de la peau : couleurs procédurales par sommet et éclairage de peau (GLSL).

Couleurs (calculées en NumPy, par sommet)
-----------------------------------------
* teinte de base selon la région : pubis, tige (un peu plus pigmentée), gland (mélange
  pondéré par `poids_gland`), couronne et sillon plus soutenus, méat plus rouge, scrotum ;
* variations de pigmentation : deux octaves de bruit 3D (taches larges et marbrure fine),
  plus une variation de rougeur ;
* veines vues par transparence : la teinte tire vers un bleu-violet sombre là où la
  visibilité calculée par la géométrie (attribut « veine ») est forte ;
* plis du scrotum : creux plus sombres et plus rouges (attribut « pli ») ;
* occlusion des creux : courbure concave mesurée sur le maillage à deux échelles (fine : plis
  de la peau, rides ; large : sillon balano-préputial, pied de la couronne, jonctions), qui
  assombrit et rougit la teinte (la lumière y entre moins, le sang y transparaît davantage).

Éclairage (fragment shader, injecté après celui de VTK)
-------------------------------------------------------
* diffusion sous-cutanée approchée par un éclairage « enveloppant » dont l'enveloppe dépend
  de la couleur : (N·L + w_c) / (1 + w_c), w = diffusion × (0,55 ; 0,28 ; 0,18). Le rouge
  pénètre plus loin dans l'ombre : la ligne d'ombre devient chaude et douce, au lieu du
  contraste plastique de Lambert ;
* transmission : à contre-jour, les bords minces laissent passer une lueur rouge ;
* spéculaire de Blinn-Phong normalisé à deux lobes, pondéré par Fresnel (Schlick, F₀ = 0,028,
  indice de la peau ≈ 1,4) : peu de reflet de face, plus en incidence rasante ;
* velouté : léger halo rasant (duvet, couche cornée), absent des muqueuses ;
* muqueuses humides (gland, méat, feuillet interne du prépuce ; attribut « humide ») : reflet
  plus net et plus fort (film liquide), F₀ = 0,04 ;
* micro-relief : pores épars, lignes de flexion douces, grain irrégulier et ondulations,
  définis en coordonnées du modèle (ils ne glissent pas quand la caméra bouge) et appliqués
  par perturbation de la normale à partir des dérivées écran (Mikkelsen 2010, « bump mapping » sans paramétrisation). Chaque octave
  s'efface quand elle devient plus fine qu'un pixel (pas de scintillement).

Textures de peau (option, donnees/textures_peau.json)
-----------------------------------------------------
* trois zones (peau extérieure, feuillet interne, peau du sac), chacune couleur, rugosité et
  normales ; le gland garde le rendu procédural ;
* lues en projection sur trois plans (« triplanaire ») autour de coordonnées matérielles :
  la peau de la verge dépliée sur un cylindre (angle, abscisse le long de l'axe ; prépuce
  simulé : sa place au repos), la poche du sac à sa position. Une texture suit donc le
  point de peau quand le prépuce glisse, sans couture autour de la tige ;
* la couleur module la teinte des zones de couleur (rapport à la moyenne de la texture : les
  carnations restent celles du matériau) ; la rugosité module le reflet ; les normales
  perturbent la normale par les dérivées écran, comme le micro-relief procédural, qui
  s'efface d'autant (pas de relief compté deux fois).
"""
from __future__ import annotations

import numpy as np

from ..geometrie import fonctions as F
from ..geometrie.verge import COURONNE, MEAT, SILLON


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


# --------------------------------------------------------------------------- couleurs
_VOISINS: dict = {}       # topologie → matrice de voisinage (la topologie change rarement)


def _moyenne_voisins(piece):
    """Matrice creuse de moyenne sur le sommet et ses voisins (arêtes des faces), gardée avec
    la topologie de la pièce (elle ne change pas quand seuls les points bougent)."""
    from scipy import sparse
    n = piece.nb_sommets
    q, t = np.asarray(piece.quads), np.asarray(piece.triangles)
    cle = (n, q.shape, t.shape, int(q.sum()), int(t.sum()))
    if cle in _VOISINS:
        return _VOISINS[cle]
    i, j = [], []
    for faces in (np.asarray(piece.quads), np.asarray(piece.triangles)):
        if faces.size:
            k = faces.shape[1]
            for c in range(k):
                i.append(faces[:, c])
                j.append(faces[:, (c + 1) % k])
    i, j = np.concatenate(i), np.concatenate(j)
    A = sparse.coo_matrix((np.ones(2 * len(i) + n), (np.r_[i, j, np.arange(n)], np.r_[j, i, np.arange(n)])),
                          shape=(n, n)).tocsr()
    A.data[:] = 1.0
    M = (sparse.diags(1.0 / np.asarray(A.sum(axis=1)).ravel()) @ A).tocsr()
    if len(_VOISINS) > 8:
        _VOISINS.clear()
    _VOISINS[cle] = M
    return M


def _adoucir(M, w, passes=4):
    for _ in range(passes):
        w = M @ w
    return w


def _occlusion(piece, M):
    """Creux du maillage dans [0, 1] : courbure concave, fine puis large (positions lissées)."""
    P, Nn = piece.points, piece.normales
    aretes = np.asarray(piece.quads)
    h = float(np.median(np.linalg.norm(P[aretes[:, 1]] - P[aretes[:, 0]], axis=1))) if len(aretes) else 0.05
    def creux(X, rayon):
        lap = M @ X - X
        k = 4.0 * np.einsum("ij,ij->i", lap, Nn) / max(h, 1e-6) ** 2      # courbure (1/cm)
        return np.clip(k * rayon, 0.0, 1.0)
    fin = _adoucir(M, creux(P, 0.12), 2)
    Xl = _adoucir(M, P, 12)
    large = _adoucir(M, creux(Xl, 0.6), 4)
    return np.clip(0.7 * fin + 0.9 * large, 0.0, 1.0)


def humide(nom, piece) -> np.ndarray:
    """Part de muqueuse par sommet (0 peau, 1 muqueuse) : gland, méat, feuillet interne."""
    n = piece.nb_sommets
    if nom == "scrotum":
        return np.zeros(n, dtype=np.float32)
    att = piece.attributs
    w = np.maximum(np.clip(att.get("poids_gland", np.zeros(n)), 0, 1), 0.7 * np.clip(att.get("muqueuse", np.zeros(n)), 0, 1))
    w = w * (1.0 - np.clip(att.get("poids_scrotum", 0.0), 0, 1))
    return w.astype(np.float32)


def lisseur(piece):
    """Moyenne sur les voisins, 4 passes (zones par région sans marches de la grille)."""
    if not len(np.asarray(piece.quads)):
        return None
    M = _moyenne_voisins(piece)
    return lambda w: _adoucir(M, w)


def couleurs(nom, piece, mt) -> np.ndarray:
    """Couleurs RVB (uint8) des sommets d'une pièce pour le matériau `mt`.

    Couleur de base : zones de couleur (rendu/zones.py, donnees/zones_couleur.json), puis
    variations procédurales (pigmentation, teintes du gland, muqueuse, veines, creux)."""
    from . import zones as Z
    n = piece.nb_sommets
    P = piece.points
    att = piece.attributs
    var = mt.variation
    lisser = lisseur(piece)
    c, ms = Z.melanger(nom, piece, mt, lisser)
    amp = 1.4 if nom == "scrotum" else 1.0
    if nom != "scrotum":
        hors = (1.0 - ms["gland"]) * (1.0 - ms["scrotum"])
        # tige un peu plus pigmentée que le pubis
        c *= 1.0 - (var * ms["tige"] * hors)[:, None] * np.array([0.1, 0.18, 0.2])
        reg = att.get("region")
        if reg is not None and var > 0 and lisser is not None:
            k = min(1.0, 2.0 * var)
            for zone_g, teinte in ((COURONNE, [0.05, 0.1, 0.08]), (SILLON, [0.1, 0.18, 0.15]),
                                   (MEAT, [0.22, 0.45, 0.42])):
                wz = (lisser((reg == zone_g).astype(float)) * ms["gland"])[:, None]
                c *= 1.0 - k * wz * np.array(teinte)
    muq = att.get("muqueuse")
    if nom != "scrotum" and muq is not None:
        # feuillet interne du prépuce déplié sur la tige : plus rosé, vers la teinte du gland
        m = np.clip(0.4 * muq, 0.0, 0.4)[:, None]
        c = c * (1.0 - m) + m * (0.55 * c + 0.45 * _hex(mt.gland))
    if var > 0:
        n1 = F.bruit3(P, 11, 0.7)
        n2 = F.bruit3(P, 12, 2.6)
        n3 = F.bruit3(P, 13, 1.1)
        # Deux variations distinctes : pigmentation à grande échelle et composante
        # sanguine locale. Les amplitudes RVB sont des choix de rendu.
        pigment = (var * amp * (0.07 * n1 + 0.025 * n2))[:, None]
        c *= 1.0 - pigment * np.array([0.65, 0.9, 1.1])
        muqueuse = np.maximum(att.get("poids_gland", 0.0), att.get("muqueuse", 0.0))
        sang = (var * n3 * (0.045 + 0.065 * muqueuse))[:, None]
        c *= 1.0 + sang * np.array([0.24, -1.0, -0.56])
    veine = att.get("veine")
    if veine is not None and mt.teinte_veines > 0:
        k = np.clip(veine * mt.teinte_veines * 1.5, 0.0, 0.85)[:, None]
        c = c * (1.0 - k) + k * (c * np.array([0.56, 0.63, 0.86]))
    occl = getattr(mt, "occlusion", 0.0)
    if occl > 0 and len(np.asarray(piece.quads)):
        o = occl * _occlusion(piece, _moyenne_voisins(piece))[:, None]
        c = c * (1.0 - o * np.array([0.22, 0.36, 0.34]))
    return np.clip(np.round(c), 0, 255).astype(np.uint8)


def detail(nom, piece) -> np.ndarray:
    """Quantité de micro-relief par sommet (0 lisse, 1 peau de la tige, > 1 scrotum)."""
    n = piece.nb_sommets
    if nom == "scrotum":
        return np.full(n, 1.35, dtype=np.float32)
    pg = np.clip(piece.attributs.get("poids_gland", np.zeros(n)), 0, 1)
    return (1.0 - 0.75 * pg + 0.35 * piece.attributs.get("poids_scrotum", 0)).astype(np.float32)


# --------------------------------------------------------------------------- textures
_TEXTURES: dict = {}


def config_textures() -> dict:
    from ..donnees import lire_json
    return lire_json("textures_peau.json")


def textures_disponibles() -> bool:
    from ..donnees import DOSSIER
    c = config_textures()
    racine = DOSSIER.parent / c["dossier"]
    return all((racine / z / f).is_file() for z in c["zones"] for f in c["cartes"].values())


def palettes() -> dict:
    """{palette : {zone : "#rrggbb"}} lues dans le CSV de la bibliothèque ({} s'il manque)."""
    import csv
    from ..donnees import DOSSIER
    c = config_textures()
    f = DOSSIER.parent / c["dossier"] / c.get("palettes", "palettes.csv")
    if not f.is_file():
        return {}
    out: dict = {}
    with open(f, encoding="utf-8-sig", newline="") as fh:
        for ligne in csv.DictReader(fh):
            out.setdefault(ligne["palette"], {})[ligne["zone"]] = ligne["cible_srgb"]
    return out


def textures(palette: str = ""):
    """{nom du sampler : vtkTexture} et moyennes (couleur RVB par zone, rugosité par zone),
    lues une fois par palette. Noms : peauC0..3 (couleur), peauR0..3 (rugosité), peauN0..3
    (normales). La couleur vient de la palette si elle existe, sinon de la carte commune."""
    if palette in _TEXTURES:
        return _TEXTURES[palette]
    import pyvista as pv
    from ..donnees import DOSSIER
    c = config_textures()
    racine = DOSSIER.parent / c["dossier"]
    tex, moy_c, moy_r = {}, [], []
    for i, z in enumerate(c["zones"]):
        for lettre, carte in (("C", "couleur"), ("R", "rugosite"), ("N", "normale")):
            f = racine / z / c["cartes"][carte]
            if lettre == "C" and palette:
                fp = racine / c.get("carnations", "carnations") / palette / f"{z}.png"
                f = fp if fp.is_file() else f
            t = pv.read_texture(str(f))
            t.repeat = True
            t.interpolate = True
            t.mipmap = True
            tex[f"peau{lettre}{i}"] = t
            img = np.asarray(t.to_image().point_data.active_scalars, dtype=float)[:, :3] / 255.0
            if lettre == "C":
                moy_c.append(img.mean(axis=0))
            elif lettre == "R":
                moy_r.append(float(img[:, 0].mean()))
    _TEXTURES[palette] = (tex, (moy_c, moy_r))
    return _TEXTURES[palette]


def materielles(nom, piece):
    """Deux jeux de coordonnées matérielles (cm) par sommet, (n, 3) chacun : peau de la verge
    dépliée sur un cylindre (angle, abscisse), prépuce simulé à sa place au repos ; peau du
    sac à sa position. Le shader lit chaque zone avec son jeu et fond les résultats : fondre
    les coordonnées elles-mêmes écraserait la texture en stries à la jonction verge-sac."""
    att = piece.attributs
    P = np.asarray(piece.points, dtype=np.float32)
    if nom == "scrotum" or "angle" not in att or "axial" not in att:
        return P, P
    R = float(config_textures().get("rayon_cm", 2.0))
    ang, s = np.asarray(att["angle"], float).copy(), np.asarray(att["axial"], float).copy()
    if "materiel_s" in att:
        ok = np.isfinite(att["materiel_s"])
        s[ok], ang[ok] = att["materiel_s"][ok], att["materiel_phi"][ok]
    cyl = np.column_stack([R * np.cos(ang), R * np.sin(ang), s])
    return cyl.astype(np.float32), P


def zones_texture(nom, piece) -> np.ndarray:
    """Par sommet : part de feuillet interne, part de peau du sac, 1 − part du gland."""
    n = piece.nb_sommets
    if nom == "scrotum":
        return np.tile(np.array([0.0, 1.0, 1.0], np.float32), (n, 1))
    att = piece.attributs
    z = lambda k: np.clip(np.asarray(att.get(k, np.zeros(n)), float), 0, 1)  # noqa: E731
    return np.column_stack([z("muqueuse"), z("poids_scrotum"), 1.0 - z("poids_gland")]).astype(np.float32)


# --------------------------------------------------------------------------- GLSL
VS_DEC = """//VTK::Normal::Dec
in float detailMC;
in float humideMC;
out float detailVSOutput;
out float humideVSOutput;
out vec3 posMCVSOutput;
"""

VS_IMPL = """//VTK::Normal::Impl
  detailVSOutput = detailMC;
  humideVSOutput = humideMC;
  posMCVSOutput = vertexMC.xyz;
"""

FS_DEC = """//VTK::Normal::Dec
in float detailVSOutput;
in float humideVSOutput;
in vec3 posMCVSOutput;
// peauDiffusion, peauVeloute, peauRelief, peauHumidite : uniformes déclarés par VTK (GetFragmentCustomUniforms)
float peauHash(vec3 p)
{
  p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float peauBruit(vec3 x)
{
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(peauHash(i), peauHash(i + vec3(1,0,0)), f.x),
                 mix(peauHash(i + vec3(0,1,0)), peauHash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(peauHash(i + vec3(0,0,1)), peauHash(i + vec3(1,0,1)), f.x),
                 mix(peauHash(i + vec3(0,1,1)), peauHash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
// hauteur du micro-relief (cm) ; chaque octave s'efface sous la taille d'un pixel
float peauHauteur(vec3 p, float pixel)
{
  float a1 = clamp(1.6 - pixel * 60.0 * 2.2, 0.0, 1.0);
  float a2 = clamp(1.6 - pixel * 20.0 * 2.2, 0.0, 1.0);
  float a3 = clamp(1.6 - pixel * 7.0 * 2.2, 0.0, 1.0);
  float a4 = clamp(1.6 - pixel * 2.4 * 2.2, 0.0, 1.0);
  // pores : petits creux ronds, épars
  float pores = -smoothstep(0.78, 0.92, peauBruit(p * 60.0)) * a1;
  // lignes de flexion : réseau très doux (crête large, faible), pas de craquelure
  float n1 = peauBruit(p * 20.0 + vec3(1.7));
  float n2 = peauBruit(p * 27.0 + vec3(8.3));
  float lignes = -(pow(1.0 - abs(2.0 * n1 - 1.0), 2.5) + 0.5 * pow(1.0 - abs(2.0 * n2 - 1.0), 2.5) - 0.55) * a2;
  // grain : petites bosses irrégulières (bruit fractal)
  float grain = (peauBruit(p * 7.0 + vec3(3.3)) + 0.5 * peauBruit(p * 14.0 + vec3(0.7)) - 0.75) * a3;
  // ondulation douce de grande longueur d'onde
  float ondes = (peauBruit(p * 2.4 + vec3(5.1)) - 0.5) * a4;
  return 0.0005 * pores + 0.00025 * lignes + 0.0007 * grain + 0.0012 * ondes;
}
"""


VS_DEC_TEX = """
in vec3 matMC;
in vec3 sacMC;
in vec3 zonesMC;
out vec3 matVSOutput;
out vec3 sacVSOutput;
out vec3 zonesVSOutput;
"""

VS_IMPL_TEX = """
  matVSOutput = matMC;
  sacVSOutput = sacMC;
  zonesVSOutput = zonesMC;
"""

FS_DEC_TEX = """
in vec3 matVSOutput;
in vec3 sacVSOutput;
in vec3 zonesVSOutput;
// poids des trois plans de projection, d'après l'orientation de la surface dans l'espace matériel
vec3 peauPoids(vec3 dmx, vec3 dmy)
{
  vec3 nm = cross(dmx, dmy);
  float l = length(nm);
  // coordonnées écrasées (surface sans étendue dans l'espace matériel) : trois plans à parts égales
  if (!(l > 1e-3 * length(dmx) * length(dmy) + 1e-20))
    return vec3(1.0 / 3.0);
  vec3 tw = pow(abs(nm) / l, vec3(4.0));
  return tw / (tw.x + tw.y + tw.z);
}
vec4 peauTri(sampler2D t, vec3 m, vec3 w)
{
  return texture(t, m.yz) * w.x + texture(t, m.xz) * w.y + texture(t, m.xy) * w.z;
}
// dérivées écran (x, y) de la hauteur donnée par une carte de normales (OpenGL), projetée sur
// les trois plans ; dmx, dmy : dérivées écran des coordonnées matérielles (cm)
vec2 peauPente(sampler2D t, vec3 m, vec3 w, vec3 dmx, vec3 dmy)
{
  vec3 a = texture(t, m.yz).xyz * 2.0 - 1.0;
  vec3 b = texture(t, m.xz).xyz * 2.0 - 1.0;
  vec3 c = texture(t, m.xy).xyz * 2.0 - 1.0;
  vec2 ga = -a.xy / max(a.z, 0.3);
  vec2 gb = -b.xy / max(b.z, 0.3);
  vec2 gc = -c.xy / max(c.z, 0.3);
  return vec2(w.x * dot(ga, dmx.yz) + w.y * dot(gb, dmx.xz) + w.z * dot(gc, dmx.xy),
              w.x * dot(ga, dmy.yz) + w.y * dot(gb, dmy.xz) + w.z * dot(gc, dmy.xy));
}
"""

FS_TEX = """
  // textures de peau : quatre zones, projection sur trois plans des coordonnées matérielles
  float tG = 1.0 - clamp(zonesVSOutput.z, 0.0, 1.0);
  float tI = clamp(zonesVSOutput.x, 0.0, 1.0) * (1.0 - tG);
  float tS = clamp(zonesVSOutput.y, 0.0, 1.0) * max(1.0 - tI - tG, 0.0);
  float tE = max(1.0 - tI - tS - tG, 0.0);
  float tF = 1.0;
  // verge et feuillet : peau dépliée (m) ; sac et gland : surface en place (q)
  vec3 dmx = dFdx(matVSOutput);
  vec3 dmy = dFdy(matVSOutput);
  vec3 tw = peauPoids(dmx, dmy);
  vec3 tm = matVSOutput / texEchelle;
  vec3 dqx = dFdx(sacVSOutput);
  vec3 dqy = dFdy(sacVSOutput);
  vec3 qw = peauPoids(dqx, dqy);
  vec3 tq = sacVSOutput / texEchelle;
  // Fondre deux grains indépendants (zones, plans de projection) en fait la moyenne et efface
  // le contraste : on fond les écarts à la moyenne, divisés par la norme des poids, ce qui
  // garde le même contraste partout (bande lisse et claire sinon à la jonction verge-sac).
  float km = 1.0 / sqrt(max(dot(tw, tw), 0.33));
  float kq = 1.0 / sqrt(max(dot(qw, qw), 0.33));
  vec4 zp = vec4(tE * km, tI * km, tS * kq, tG * kq) / sqrt(max(tE * tE + tI * tI + tS * tS + tG * tG, 0.25));
  vec3 tc = vec3(1.0) + zp.x * (peauTri(peauC0, tm, tw).rgb / texMoyC0 - 1.0)
                      + zp.y * (peauTri(peauC1, tm, tw).rgb / texMoyC1 - 1.0)
                      + zp.z * (peauTri(peauC2, tq, qw).rgb / texMoyC2 - 1.0)
                      + zp.w * (peauTri(peauC3, tq, qw).rgb / texMoyC3 - 1.0);
  vec3 teinte = max(mix(vec3(1.0), tc, texCouleur), vec3(0.0));
  diffuseColor *= teinte;
  ambientColor *= teinte;
  float trMoy = dot(vec4(tE, tI, tS, tG), texMoyR);
  float tr = trMoy + zp.x * (peauTri(peauR0, tm, tw).r - texMoyR.x) + zp.y * (peauTri(peauR1, tm, tw).r - texMoyR.y)
                   + zp.z * (peauTri(peauR2, tq, qw).r - texMoyR.z) + zp.w * (peauTri(peauR3, tq, qw).r - texMoyR.w);
  // reflet : plus fort là où la peau est plus lisse que la moyenne de sa texture
  float tReflet = clamp(mix(1.0, (1.0 - tr) / max(1.0 - trMoy, 0.05), texRugosite), 0.2, 2.5);
  vec2 tdh = (zp.x * peauPente(peauN0, tm, tw, dmx, dmy) + zp.y * peauPente(peauN1, tm, tw, dmx, dmy)
            + zp.z * peauPente(peauN2, tq, qw, dqx, dqy) + zp.w * peauPente(peauN3, tq, qw, dqx, dqy))
             * texPente * texRelief;
"""


def fs_impl(nb_lumieres, textures=False):
    """Code de l'éclairage de peau pour `nb_lumieres` lumières directionnelles (VTK nomme
    leurs uniformes lightColor{i} et lightDirectionVC{i})."""
    lignes = ["""  {""" + (FS_TEX if textures else """
  float tReflet = 1.0;
  float tF = 0.0;
  vec2 tdh = vec2(0.0);
  float texRelief = 0.0;""") + """
  vec3 N = normalVCVSOutput;
  vec3 V = (cameraParallel == 1) ? vec3(0.0, 0.0, 1.0) : normalize(-vertexVC.xyz);
  vec3 dpdx = dFdx(vertexVC.xyz);
  vec3 dpdy = dFdy(vertexVC.xyz);
  float pixel = max(length(dpdx), length(dpdy));
  // micro-relief procédural, réduit là où les textures donnent déjà le relief
  float hb = peauRelief * detailVSOutput * peauHauteur(posMCVSOutput, pixel)
           * (1.0 - 0.7 * clamp(texRelief, 0.0, 1.0) * tF);
  float dhx = dFdx(hb) + tdh.x;
  float dhy = dFdy(hb) + tdh.y;
  vec3 r1 = cross(dpdy, N);
  vec3 r2 = cross(N, dpdx);
  float det = dot(dpdx, r1);
  vec3 grad = sign(det) * (dhx * r1 + dhy * r2);
  N = normalize(abs(det) * N - grad);
  vec3 enveloppe = peauDiffusion * vec3(0.55, 0.28, 0.18);
  vec3 dif = vec3(0.0);
  vec3 spe = vec3(0.0);
  vec3 trans = vec3(0.0);
  float nv = max(dot(N, V), 0.0);
  // muqueuse humide : film liquide, reflet plus net et plus fort
  float humide = clamp(humideVSOutput * peauHumidite, 0.0, 1.0);
  float p1 = specularPower * (1.0 + 3.0 * humide);
  float p2 = max(specularPower * 0.22, 2.0);
  float f0 = mix(0.028, 0.04, humide);
  float gain = (1.0 + 1.4 * humide) * tReflet;"""]
    for i in range(nb_lumieres):
        lignes.append(f"""  {{
    vec3 L = -lightDirectionVC{i};
    float nl = dot(N, L);
    dif += clamp((vec3(nl) + enveloppe) / (1.0 + enveloppe), 0.0, 1.0) * lightColor{i};
    vec3 H = normalize(L + V);
    float nh = max(dot(N, H), 0.0);
    float fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float lobes = 0.7 * (p1 + 8.0) / 25.13 * pow(nh, p1) + 0.3 * (p2 + 8.0) / 25.13 * pow(nh, p2);
    spe += gain * lobes * fr * max(nl, 0.0) * lightColor{i};
    trans += pow(max(dot(V, -L), 0.0), 4.0) * pow(1.0 - nv, 2.0) * lightColor{i};
  }}""")
    lignes.append("""  float rim = pow(1.0 - nv, 3.0) * peauVeloute * (1.0 - humide);
  vec3 couleur = ambientColor + dif * diffuseColor + spe * specularColor * 3.0
               + trans * peauDiffusion * vec3(0.55, 0.16, 0.10) * diffuseColor
               + rim * 0.35 * diffuseColor;
  fragOutput0 = vec4(couleur, opacity);
  }
  //VTK::Light::Impl""")
    return "\n".join(lignes)


def nombre_lumieres(renderer):
    """Nombre de lumières allumées si elles sont toutes directionnelles (sinon None : le
    shader de peau ne s'applique pas et VTK garde son éclairage)."""
    n = 0
    lums = renderer.GetLights()
    lums.InitTraversal()
    for _ in range(lums.GetNumberOfItems()):
        lum = lums.GetNextItem()
        if not lum.GetSwitch():
            continue
        if lum.GetPositional():
            return None
        n += 1
    return n if n >= 2 else None
