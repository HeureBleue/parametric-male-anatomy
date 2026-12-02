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


def couleurs(nom, piece, mt) -> np.ndarray:
    """Couleurs RVB (uint8) des sommets d'une pièce pour le matériau `mt`."""
    n = piece.nb_sommets
    P = piece.points
    att = piece.attributs
    var = mt.variation
    if nom == "scrotum":
        c = np.tile(_hex(mt.scrotum), (n, 1))
        pli = att.get("pli")
        if pli is not None:
            creux = np.clip(pli, 0.0, 1.0)[:, None]
            c = c * (1.0 - 0.16 * creux * np.array([0.8, 1.0, 1.0]))
        amp = 1.4
    else:
        peau = _hex(mt.peau)
        tige = peau * (1.0 - var * np.array([0.1, 0.18, 0.2]))   # tige un peu plus pigmentée que le pubis
        a = att.get("axial", np.zeros(n))
        w_t = F.rampe(a, -0.4, 1.2)[:, None]
        c = (1.0 - w_t) * peau + w_t * tige
        g = _hex(mt.gland)
        w = np.clip(att.get("poids_gland", np.zeros(n)) * mt.teinte_gland, 0, 1)[:, None]
        reg = att.get("region")
        cg = np.tile(g, (n, 1))
        if reg is not None and var > 0:
            k = min(1.0, 2.0 * var)
            # zones lissées sur le maillage : une teinte par zone franche dessinait les marches
            # de la grille le long de la couronne
            M = _moyenne_voisins(piece)
            for zone, teinte in ((COURONNE, [0.05, 0.1, 0.08]), (SILLON, [0.1, 0.18, 0.15]),
                                 (MEAT, [0.22, 0.45, 0.42])):
                wz = _adoucir(M, (reg == zone).astype(float))[:, None]
                cg *= 1.0 - k * wz * np.array(teinte)
        c = (1.0 - w) * c + w * cg
        amp = 1.0
        if "poids_scrotum" in att:
            ws = att["poids_scrotum"][:, None]
            pli = np.clip(att["pli"], 0, 1)[:, None]
            cs = _hex(mt.scrotum) * (1 - 0.16 * pli * np.array([0.8, 1.0, 1.0]))
            c = (1 - ws) * c + ws * cs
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


def fs_impl(nb_lumieres):
    """Code de l'éclairage de peau pour `nb_lumieres` lumières directionnelles (VTK nomme
    leurs uniformes lightColor{i} et lightDirectionVC{i})."""
    lignes = ["""  {
  vec3 N = normalVCVSOutput;
  vec3 V = (cameraParallel == 1) ? vec3(0.0, 0.0, 1.0) : normalize(-vertexVC.xyz);
  vec3 dpdx = dFdx(vertexVC.xyz);
  vec3 dpdy = dFdy(vertexVC.xyz);
  float pixel = max(length(dpdx), length(dpdy));
  float hb = peauRelief * detailVSOutput * peauHauteur(posMCVSOutput, pixel);
  float dhx = dFdx(hb);
  float dhy = dFdy(hb);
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
  float gain = 1.0 + 1.4 * humide;"""]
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
