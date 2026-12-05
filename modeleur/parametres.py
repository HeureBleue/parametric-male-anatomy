"""Paramètres du modèle : définitions, bornes, valeurs par défaut, (dé)sérialisation.

Chaque réglage est un champ de dataclass déclaré avec `reglage(...)`, `entier(...)` ou
`interrupteur(...)`. Les métadonnées (bornes, pas, unité, libellé, aide) servent à la
fois à valider les fichiers JSON et à construire automatiquement les curseurs de
l'interface : pour ajouter un paramètre, on ajoute une ligne ici et on l'utilise dans
le moteur géométrique, rien d'autre.

Unités : centimètres et degrés. Repère du monde :
    +z vers l'avant du sujet (sortie de la paroi pubienne),
    +y vers le haut,
    +x vers la gauche du sujet.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

VERSION_FORMAT = 3   # 2 : paramétrisation du schéma (plans, h, w, L, θ, R) ; 3 : veines ramifiées


def _tr(texte, **valeurs):
    from .i18n import tr          # import tardif : i18n n'importe rien du modèle
    return tr(texte, **valeurs)


def reglage(defaut, mini, maxi, pas=0.01, unite="", libelle="", aide="", notation=None, cote=""):
    """Réglage réel borné.

    `notation` = (symbole, indice) reprend la notation du schéma, par exemple ("h", "d,p")
    pour h_{d,p} ; `cote` est le repère du schéma (« A-1 » : vue latérale, cote 1).
    """
    return field(default=defaut, metadata=dict(type="float", mini=mini, maxi=maxi, pas=pas,
                                               unite=unite, libelle=libelle, aide=aide,
                                               notation=notation, cote=cote))


def notation_texte(meta: dict) -> str:
    """Notation en texte brut (« h_d,p ») ou chaîne vide."""
    n = meta.get("notation")
    return f"{n[0]}_{n[1]}" if n else ""


def notation_html(meta: dict) -> str:
    """Notation en texte enrichi Qt (« <i>h</i><sub>d,p</sub> ») ou chaîne vide."""
    n = meta.get("notation")
    return f"<i>{n[0]}</i><sub>{n[1]}</sub>" if n else ""


def entier(defaut, mini, maxi, libelle="", aide="", pas=1, unite=""):
    """Réglage entier borné."""
    return field(default=defaut, metadata=dict(type="int", mini=mini, maxi=maxi, pas=pas,
                                               unite=unite, libelle=libelle, aide=aide))


def interrupteur(defaut, libelle="", aide=""):
    """Réglage oui / non."""
    return field(default=defaut, metadata=dict(type="bool", libelle=libelle, aide=aide))


# =========================================================================== groupes
# Les groupes « A », « B » et « C » reprennent le schéma de paramétrisation géométrique
# (vue latérale, vue du dessus, coupe transversale) : mêmes grandeurs, même vocabulaire,
# mêmes notations. Indices : p = proximal, i = intermédiaire, d = distal ; pour h, le
# premier indice est d = dorsal ou v = ventral. Les autres planches (D gland de profil, E dessous
# du gland et méat, F prépuce, G posture, H scrotum, I socle, J anatomie interne) sont dessinées
# dans l'onglet « Schémas » de l'application ; `cote` renvoie au repère de chaque réglage.
#
# Les trois plans de référence sont perpendiculaires à l'axe longitudinal :
#     plan proximal       a = a_p (fin du raccord avec le pubis)
#     plan intermédiaire  a = a_p + L_p
#     plan pré-coronal    a = a_p + L_p + L_i
#     couronne (dorsale)  a = a_p + L_p + L_i + L_c
#     pointe du gland     a = a_p + L_p + L_i + L_c + longueur du gland
@dataclass
class Erection:
    TITRE: ClassVar[str] = "Érection (physique)"
    taux: float = reglage(
        100.0, 0.0, 120.0, 1.0, "%", "Érection",
        aide="Pilote la pression dans les corps caverneux (≈ 8 mmHg au repos, 100 mmHg à 100 %, "
             "jusqu'à 250 mmHg en phase rigide au-delà). Les tailles, l'angle et la tombée sous le "
             "poids en découlent. À 100 %, le modèle est exactement celui des paramètres.")
    rapport_longueur: float = reglage(
        0.70, 0.35, 0.98, 0.01, "", "Longueur au repos / en érection",
        aide="« Grower » (petit rapport) ↔ « shower » (rapport proche de 1). Moyenne publiée : "
             "9,2 cm au repos pour 13,1 cm en érection, soit 0,70 (Veale 2015).")
    rapport_circonference: float = reglage(
        0.80, 0.5, 0.98, 0.01, "", "Circonférence au repos / en érection",
        aide="Moyenne publiée : 9,3 cm au repos pour 11,7 cm en érection, soit 0,80 (Veale 2015).")
    rapport_gland: float = reglage(
        0.85, 0.6, 0.99, 0.01, "", "Gland au repos / en érection",
        aide="Le gland (tissu spongieux, basse pression) gonfle moins que la tige (hypothèse).")
    tonus: float = reglage(
        0.0, -1.0, 1.0, 0.05, "", "Tonus au repos (chaleur ↔ froid)",
        aide="Positif : froid, stress, tissu rétracté (plus petit au repos). Négatif : chaleur, "
             "détente. Sans effet à 100 %.")
    souplesse_peau: float = reglage(
        1.0, 0.2, 3.0, 0.05, "", "Peau : souplesse",
        aide="Peau simulée : plus souple, elle adhère moins au corps et tombe davantage sous son "
             "poids (prépuce qui pend au repos). Sans effet à 100 %.")
    couplage: bool = interrupteur(
        True, "Verge posée sur le scrotum simulé",
        "La tige (poutre sous son poids) s'appuie sur le sac réellement simulé, qui se déforme "
        "sous elle ; on alterne les deux calculs jusqu'à l'accord. Décoché : le sac est estimé "
        "par une ellipse (plus rapide). Sans effet à 100 %.")
    plis_peau: float = reglage(
        1.0, 0.0, 3.0, 0.05, "", "Peau : plis au repos",
        aide="Hauteur des plis là où la peau, plus grande que la tige au repos, est comprimée "
             "(1 = hauteur qui conserve la longueur de peau). Sans effet à 100 %.")


@dataclass
class AxeLongitudinal:
    TITRE: ClassVar[str] = "A · Axe longitudinal et flexions"
    longueur_proximale: float = reglage(
        4.5, 1.0, 14.0, 0.05, "cm", "Longueur proximale", notation=("L", "p"), cote="A-7",
        aide="Distance, le long de l'axe longitudinal, du plan proximal au plan intermédiaire.")
    longueur_intermediaire: float = reglage(
        4.2, 1.0, 14.0, 0.05, "cm", "Longueur intermédiaire", notation=("L", "i"), cote="A-8",
        aide="Distance, le long de l'axe, du plan intermédiaire au plan pré-coronal.")
    longueur_precoronale: float = reglage(
        1.0, 0.3, 4.0, 0.05, "cm", "Longueur pré-coronale", notation=("L", "c"), cote="A-13",
        aide="Distance, le long de l'axe, du plan pré-coronal au sommet dorsal de la couronne du gland. "
             "Le sillon balano-préputial se trouve dans cet intervalle.")
    flexion_proximale: float = reglage(
        0.0, -90.0, 90.0, 0.5, "°", "Angle de flexion sagittale proximal", notation=("θ", "p"), cote="A-9",
        aide="Angle entre le plan proximal et le plan intermédiaire (rotation totale de l'axe sur L_p), "
             "positif vers le côté dorsal. C'est un angle de flexion, pas une courbure locale : la courbure "
             "est répartie en douceur et s'annule aux plans proximal et pré-coronal. L'élévation à la racine "
             "(posture) s'y ajoute.")
    flexion_distale: float = reglage(
        0.0, -90.0, 90.0, 0.5, "°", "Angle de flexion sagittale distal", notation=("θ", "d"), cote="A-10",
        aide="Angle entre le plan intermédiaire et le plan pré-coronal (rotation totale de l'axe sur L_i), "
             "positif vers le côté dorsal.")


@dataclass
class Epaisseurs:
    TITRE: ClassVar[str] = "A · Épaisseurs dorsales et ventrales"
    dorsale_proximale: float = reglage(
        1.60, 0.5, 4.0, 0.01, "cm", "Épaisseur dorsale proximale", notation=("h", "d,p"), cote="A-1",
        aide="Distance de l'axe longitudinal à la surface dorsale, dans le plan proximal.")
    ventrale_proximale: float = reglage(
        2.10, 0.5, 4.5, 0.01, "cm", "Épaisseur ventrale proximale", notation=("h", "v,p"), cote="A-2",
        aide="Distance de l'axe longitudinal à la surface ventrale, dans le plan proximal.")
    dorsale_intermediaire: float = reglage(
        1.58, 0.5, 4.0, 0.01, "cm", "Épaisseur dorsale intermédiaire", notation=("h", "d,i"), cote="A-5",
        aide="Distance de l'axe à la surface dorsale, dans le plan intermédiaire.")
    ventrale_intermediaire: float = reglage(
        2.04, 0.5, 4.5, 0.01, "cm", "Épaisseur ventrale intermédiaire", notation=("h", "v,i"), cote="A-6",
        aide="Distance de l'axe à la surface ventrale, dans le plan intermédiaire.")
    dorsale_distale: float = reglage(
        1.50, 0.5, 4.0, 0.01, "cm", "Épaisseur dorsale distale", notation=("h", "d,d"), cote="A-3",
        aide="Distance de l'axe à la surface dorsale, dans le plan pré-coronal.")
    ventrale_distale: float = reglage(
        1.95, 0.5, 4.5, 0.01, "cm", "Épaisseur ventrale distale", notation=("h", "v,d"), cote="A-4",
        aide="Distance de l'axe à la surface ventrale, dans le plan pré-coronal.")


@dataclass
class Largeurs:
    TITRE: ClassVar[str] = "B · Largeurs (vue du dessus)"
    proximale: float = reglage(
        4.00, 1.0, 8.0, 0.01, "cm", "Largeur proximale", notation=("w", "p"), cote="B-1",
        aide="Largeur totale dans le plan proximal, mesurée au niveau de l'axe longitudinal "
             "(c'est la plus grande largeur de la section).")
    intermediaire: float = reglage(
        3.98, 1.0, 8.0, 0.01, "cm", "Largeur intermédiaire", notation=("w", "i"), cote="B-3",
        aide="Largeur totale dans le plan intermédiaire.")
    distale: float = reglage(
        3.80, 1.0, 8.0, 0.01, "cm", "Largeur distale", notation=("w", "d"), cote="B-2",
        aide="Largeur totale dans le plan pré-coronal.")


@dataclass
class Coupe:
    TITRE: ClassVar[str] = "C · Coupe transversale"
    arrondi_section: float = reglage(
        0.0, 0.0, 100.0, 1.0, "%", "Arrondi de la section",
        aide="Arrondit la tige et la couronne en vue de face. À 100 %, les flancs suivent "
             "des demi-ellipses définies par la largeur et les épaisseurs dorsale et ventrale.", cote="C-3")
    decalage_spongieux: float = reglage(
        1.32, 0.3, 3.5, 0.01, "cm", "Décalage ventral spongieux", notation=("δ", "s"), cote="C-1",
        aide="Distance de l'axe longitudinal (entre les corps caverneux) au centre du corps spongieux, "
             "vers le côté ventral. L'axe du corps spongieux suit l'axe longitudinal à cette distance.")
    rayon_spongieux: float = reglage(
        0.62, 0.2, 1.5, 0.01, "cm", "Rayon du corps spongieux", notation=("R", "s"), cote="C-2",
        aide="Sur la ligne médiane ventrale, le contour suit un arc concentrique au corps spongieux qui "
             "passe par h_v ; R_s règle l'étendue angulaire de ce relief. Si h_v = δ_s + R_s, le corps "
             "spongieux est tangent au contour ; si δ_s + R_s dépasse h_v, il fait saillie et l'épaisseur "
             "ventrale devient δ_s + R_s.")
    aplatissement_dorsal: float = reglage(
        0.30, 0.0, 1.0, 0.01, "", "Aplatissement dorsal",
        aide="0 : demi-section dorsale elliptique ; 1 : face dorsale nettement aplatie "
             "(exposant de superellipse 2 → 4). Ne change ni h_d ni w.", cote="C-4")
    sillon_dorsal: float = reglage(
        0.02, 0.0, 0.12, 0.005, "× h", "Sillon dorsal médian",
        aide="Léger creux entre les deux corps caverneux, en fraction de h_d. Les mesures de h_d "
             "sont prises hors sillon.", cote="C-5")
    sillons_ventraux: float = reglage(
        0.02, 0.0, 0.12, 0.005, "× h", "Sillons latéro-ventraux",
        aide="Creux de part et d'autre du corps spongieux, en fraction de h_v.", cote="C-6")


@dataclass
class Gland:
    TITRE: ClassVar[str] = "A · Gland : couronne et sphère apicale"
    rayon_coronal: float = reglage(
        0.45, 0.1, 1.5, 0.01, "cm", "Rayon coronal dorsal", notation=("R", "c"), cote="A-11",
        aide="Rayon du cercle de construction du bord de la couronne, dans le plan sagittal, côté "
             "dorsal. Le profil du gland est tangent à ce cercle et à la sphère apicale.")
    rayon_apical: float = reglage(
        1.45, 0.3, 3.0, 0.01, "cm", "Rayon de la sphère apicale", notation=("R", "a"), cote="A-12",
        aide="Rayon de la sphère qui forme la pointe du gland.")
    abaissement_apical: float = reglage(
        0.0, -1.0, 1.5, 0.05, "cm", "Abaissement de la sphère apicale",
        aide="Déplace la pointe vers le côté ventral. Une valeur négative la relève.", cote="D-1")
    creux_dorsal: float = reglage(
        0.0, 0.0, 0.65, 0.01, "cm", "Creux dorsal du gland",
        aide="Profondeur du creux entre la couronne et l’arrondi apical, sur le dessus du gland.", cote="D-2")
    longueur: float = reglage(
        3.4, 1.0, 7.0, 0.05, "cm", "Longueur du gland",
        aide="Distance, le long de l'axe, du sommet dorsal de la couronne à la pointe.", cote="D-3")
    saillie_couronne: float = reglage(
        0.25, 0.0, 1.0, 0.01, "cm", "Saillie de la couronne",
        aide="Hauteur du sommet de la couronne au-dessus de la surface de la tige, côté dorsal ; "
             "elle diminue vers le côté ventral.", cote="D-4")
    obliquite_couronne: float = reglage(
        1.0, 0.0, 3.0, 0.05, "cm", "Obliquité de la couronne",
        aide="Avancée de la couronne vers la pointe du côté ventral par rapport au côté dorsal.", cote="D-5")
    profondeur_sillon: float = reglage(
        0.12, 0.0, 0.5, 0.01, "cm", "Profondeur du sillon",
        aide="Creux du sillon balano-préputial, au pied de la face postérieure de la couronne.", cote="D-6")
    largeur_sillon: float = reglage(
        0.5, 0.2, 2.0, 0.05, "cm", "Largeur du sillon", cote="D-7")
    encoche_frein: float = reglage(
        0.45, 0.0, 1.5, 0.05, "cm", "Encoche ventrale en V",
        aide="Avancée de la couronne en V sur la ligne médiane ventrale, vers le méat.", cote="E-1")
    largeur_encoche: float = reglage(
        30.0, 8.0, 80.0, 1.0, "°", "Largeur de l'encoche", cote="E-2")
    v_frein: float = reglage(
        0.12, 0.0, 0.5, 0.01, "cm", "V ventral jusqu'au méat",
        aide="Sous le gland, les deux bords de la couronne convergent en V depuis le frein "
             "jusqu'à la commissure ventrale du méat ; entre eux, la zone du frein est en "
             "retrait. Profondeur de ce retrait au pied du V (0 : pas de V).", cote="E-3")
    frein: float = reglage(
        0.06, 0.0, 0.25, 0.005, "cm", "Relief du frein",
        aide="Pli médian ventral reliant la tige au gland à travers le sillon.", cote="E-4")
    meat_longueur: float = reglage(
        0.65, 0.0, 1.4, 0.05, "cm", "Méat : longueur de la fente", cote="E-5")
    meat_largeur: float = reglage(
        0.10, 0.03, 0.3, 0.01, "cm", "Méat : largeur de la fente", cote="E-6")
    meat_profondeur: float = reglage(
        0.18, 0.0, 0.5, 0.01, "cm", "Méat : profondeur", cote="E-7")
    meat_decalage: float = reglage(
        0.15, -0.3, 0.8, 0.01, "cm", "Méat : décalage ventral",
        aide="Position du centre de la fente par rapport à la pointe, vers le côté ventral.", cote="E-8")


@dataclass
class Prepuce:
    TITRE: ClassVar[str] = "Prépuce"
    peau_continue: bool = interrupteur(
        False, "Ancien raccord + peau disponible (expérimental)",
        "Ancien mode : redistribue la peau disponible sur la tige et, si la peau unique du "
        "scrotum est décochée, soude le sac à la racine par un congé voxelisé. La jonction "
        "verge-scrotum se règle désormais dans Scrotum → « Peau unique verge-scrotum ».")
    longueur_peau: float = reglage(
        9.7, 2.0, 28.0, 0.1, "cm", "Longueur de peau disponible",
        "Longueur de référence sur la tige pour le mode peau continue. "
        "Quand la tige raccourcit, une partie de la réserve avance le prépuce et le reste forme des plis.")
    present: bool = interrupteur(
        True, "Prépuce présent", "Décocher pour une verge circoncise.")
    physique: bool = interrupteur(
        False, "Prépuce physique (prototype)",
        "Prototype : le prépuce est une peau élastique simulée sur le corps de la verge : collée "
        "sur la tige, serrée vers l'orifice, elle ne traverse pas le gland et subit la pesanteur. "
        "Ses dimensions sont celles de l'érection complète : quand la verge rétrécit, la même peau "
        "avance et plisse. « Couverture du gland » donne la position de repos en érection ; la "
        "rétraction se manipule avec « Rétraction / avancée ».")
    ouverture: float = reglage(
        1.0, 0.1, 2.0, 0.01, "cm", "Rayon de repos de l'orifice",
        "Prépuce physique : rayon de l'orifice quand la peau n'est pas tendue. Petit : l'orifice "
        "serre et doit s'étirer pour passer le gland.")
    manipulation: float = reglage(
        0.0, -100.0, 100.0, 1.0, "%", "Rétraction / avancée",
        "Prépuce physique : déplace la peau depuis sa position de repos. −100 % : rétracté, le "
        "feuillet interne retourné sur la tige ; +100 % : avancé au maximum.")
    couverture: float = reglage(
        0.0, 0.0, 1.0, 0.01, "", "Couverture du gland",
        "0 : rétracté derrière la couronne ; 1 : couvre entièrement le gland.", cote="F-1")
    epaisseur: float = reglage(
        0.22, 0.05, 0.6, 0.01, "cm", "Épaisseur",
        "Épaisseur du double feuillet au niveau du gland ; règle aussi l'arrondi du bord libre.", cote="F-2")
    debord: float = reglage(
        0.5, 0.0, 3.0, 0.05, "cm", "Débord au-delà de la pointe",
        "Longueur de prépuce qui dépasse la pointe du gland quand il est entièrement couvrant.", cote="F-3")
    forme_bout: float = reglage(
        1.6, 1.1, 3.0, 0.05, "", "Forme du bout",
        "Exposant du profil quand le prépuce couvre le gland : petit = effilé, grand = arrondi.", cote="F-4")
    pli: float = reglage(
        0.15, 0.0, 0.8, 0.01, "cm", "Bourrelet rétracté",
        "Épaisseur du bourrelet formé par le prépuce rétracté derrière la couronne.", cote="F-6")
    relief_bord: float = reglage(
        100.0, 0.0, 100.0, 1.0, "%", "Relief du bord du prépuce",
        "À 0 %, le bord épouse le contour sous-jacent derrière le gland. "
        "À 100 %, il conserve toute la saillie de l’épaisseur et du bourrelet.", cote="F-9")
    orifice: float = reglage(
        0.15, 0.0, 0.5, 0.01, "cm", "Profondeur de l'orifice",
        "Creux de l'orifice préputial quand le gland est couvert.", cote="F-5")
    pans_frein: float = reglage(
        1.0, 0.0, 1.5, 0.01, "", "Pans du frein",
        "Prépuce rétracté : le bord libre avance en V sur la face ventrale vers l'insertion du frein. "
        "0 : bord droit, sans pans ; 1 : avancée naturelle.", cote="F-8")
    recul: float = reglage(
        0.0, 0.0, 6.0, 0.05, "cm", "Recul du bourrelet rétracté",
        "Prépuce rétracté : distance supplémentaire entre la couronne et le bourrelet. En érection, "
        "le feuillet interne se déplie sur la tige et le bourrelet se retrouve souvent 2 à 4 cm "
        "sous la couronne ; la peau entre les deux (feuillet interne) est un peu plus rosée.", cote="F-7")


@dataclass
class Posture:
    TITRE: ClassVar[str] = "Posture"
    elevation: float = reglage(
        20.0, -80.0, 80.0, 0.5, "°", "Élévation à la racine",
        "Angle de l'axe par rapport à l'horizontale, pris dans la zone de redressement au départ "
        "de la verge. Positif vers le haut. Il s'ajoute aux flexions θ_p et θ_d.", cote="G-1")
    raccord_elevation: float = reglage(
        3.0, 0.5, 10.0, 0.1, "cm", "Longueur de redressement",
        "Longueur, depuis la paroi pubienne, sur laquelle l'élévation s'établit. Allongée "
        "automatiquement si elle provoquerait une auto-intersection.", cote="G-2")
    azimut: float = reglage(
        0.0, -40.0, 40.0, 0.5, "°", "Orientation latérale",
        "Déviation latérale à la racine. Positif vers la gauche du sujet.", cote="G-3")
    courbure_laterale: float = reglage(
        0.0, -60.0, 60.0, 0.5, "°", "Courbure latérale",
        "Angle total de flexion latérale de la tige ; positif vers la gauche du sujet.", cote="G-4")
    position_courbure_laterale: float = reglage(
        0.5, 0.0, 1.0, 0.01, "", "Position de la courbure latérale",
        "Endroit où la flexion latérale est concentrée, en fraction de la longueur (0 base, 1 pointe).", cote="G-5")
    etendue_courbure_laterale: float = reglage(
        0.4, 0.05, 1.0, 0.01, "", "Étendue de la courbure latérale", cote="G-6")
    torsion: float = reglage(
        0.0, -60.0, 60.0, 0.5, "°", "Torsion axiale",
        "Rotation progressive des sections autour de l'axe, de la base à la pointe.", cote="G-7")
    gravite_inclinaison: float = reglage(
        0.0, -90.0, 180.0, 1.0, "°", "Pesanteur : inclinaison du corps",
        "0° : debout. 90° : couché sur le dos. −90° : à plat ventre. 180° : tête en bas. "
        "Pour l'instant, seul le cœur physique (scrotum) en tient compte.")
    gravite_roulis: float = reglage(
        0.0, -90.0, 90.0, 1.0, "°", "Pesanteur : couché sur le côté",
        "0° : aucun. 90° : couché sur le côté gauche. −90° : sur le côté droit. "
        "Pour l'instant, seul le cœur physique (scrotum) en tient compte.")


@dataclass
class Details:
    TITRE: ClassVar[str] = "Détails de surface"
    raphe: float = reglage(
        0.03, 0.0, 0.12, 0.005, "cm", "Raphé ventral",
        "Fin relief sur la ligne médiane ventrale de la tige.", cote="C-7")
    veines: bool = interrupteur(
        True, "Veines superficielles",
        "Réseau ramifié généré à partir de la base : veine dorsale superficielle sur la ligne "
        "médiane du dos, troncs latéraux et affluents qui font le tour de la tige.")
    veines_dorsale_double: bool = interrupteur(
        False, "Veines : veine dorsale dédoublée",
        "Variante anatomique : la veine dorsale se divise près de la base en deux veines "
        "dorsolatérales qui longent le dos. Par défaut, une seule veine suit la ligne médiane "
        "et ne se divise qu'à l'approche du gland.")
    veines_laterales: int = entier(
        2, 0, 4, "Veines : troncs latéraux", "Veines qui partent de la base sur les flancs, en plus du tronc dorsal.")
    veines_ramification: float = reglage(
        0.5, 0.0, 1.0, 0.01, "", "Veines : ramification",
        "Probabilité de division le long d'un vaisseau : 0, quelques gros troncs ; 1, réseau dense.")
    veines_etalement: float = reglage(
        0.5, 0.0, 1.0, 0.01, "", "Veines : étalement",
        "Tendance des affluents à faire le tour de la tige (trajet oblique des veines circonflexes).")
    veines_calibre: float = reglage(
        0.32, 0.1, 0.7, 0.01, "cm", "Veines : calibre", "Diamètre du tronc dorsal à la base.")
    veines_saillie: float = reglage(
        0.07, 0.0, 0.25, 0.005, "cm", "Veines : saillie", "Relief du tronc dorsal sous la peau.")
    veines_profondeur: float = reglage(
        0.35, 0.0, 1.0, 0.01, "", "Veines : profondeur",
        "0 : juste sous la peau, relief net et teinte marquée ; 1 : profondes, relief large et "
        "estompé, à peine visibles.")
    veines_sinuosite: float = reglage(0.4, 0.0, 1.0, 0.01, "", "Veines : sinuosité")
    veines_graine: int = entier(
        7, 0, 9999, "Veines : tirage",
        "Graine du générateur aléatoire : chaque valeur donne un autre réseau, reproductible.")


@dataclass
class Socle:
    TITRE: ClassVar[str] = "Socle pubien"
    present: bool = interrupteur(
        True, "Socle pubien",
        "Paroi pubienne arrondie d'où part la verge. Décocher pour une base simplement fermée.")
    rayon_raccord: float = reglage(
        0.9, 0.0, 3.0, 0.05, "cm", "Rayon du raccord",
        "Congé lisse (G2) entre la paroi et la tige.", cote="I-1")
    demi_largeur: float = reglage(7.5, 3.0, 20.0, 0.1, "cm", "Demi-largeur", cote="I-2")
    hauteur_haut: float = reglage(6.0, 3.0, 20.0, 0.1, "cm", "Étendue vers le haut", cote="I-3")
    hauteur_bas: float = reglage(8.5, 3.0, 20.0, 0.1, "cm", "Étendue vers le bas", cote="I-4")
    epaisseur: float = reglage(3.0, 1.0, 12.0, 0.1, "cm", "Épaisseur", cote="I-5")
    bombement: float = reglage(
        1.2, 0.0, 4.0, 0.05, "cm", "Bombement du pubis",
        "Saillie du mont du pubis : la paroi recule en s'éloignant de la base de la verge.", cote="I-6")
    arrondi: float = reglage(1.0, 0.2, 3.0, 0.05, "cm", "Arrondi des bords", cote="I-7")
    recul_perinee: float = reglage(
        4.0, 0.0, 10.0, 0.1, "cm", "Recul du périnée",
        "Sous la racine, la peau ne descend pas à la verticale : elle recule vers l'entrejambe. "
        "Recul atteint au bas du socle ; le scrotum pend dans ce creux, sous la verge.", cote="I-9")
    ecart_cuisses: float = reglage(
        6.0, 2.0, 9.0, 0.1, "cm", "Demi-écart des cuisses",
        "Demi-largeur de l'espace entre les cuisses : seul cet espace recule, les cuisses restent "
        "en avant de part et d'autre du scrotum.", cote="I-10")
    pli_aine: float = reglage(
        0.5, 0.0, 2.0, 0.05, "cm", "Pli de l'aine",
        "Profondeur du sillon entre le haut des cuisses et le creux du périnée.", cote="I-11")
    coussinet: float = reglage(
        1.5, 0.0, 8.0, 0.1, "cm", "Coussinet graisseux pubien (mesure)",
        "Épaisseur de graisse entre la peau du pubis et l'os, écrasée quand on enfonce la règle "
        "jusqu'à l'os. Ne change pas la forme : sert seulement à la mesure « os pressé » "
        "(environ 1 à 2 cm chez une personne mince, davantage avec du surpoids).", cote="I-8")


@dataclass
class Scrotum:
    TITRE: ClassVar[str] = "Scrotum"
    present: bool = interrupteur(True, "Afficher le scrotum")
    physique: bool = interrupteur(
        True, "Physique du tissu",
        "Deux testicules dans un sac de peau élastique, à l'équilibre sous la pesanteur "
        "(contacts avec la paroi et la verge). Décoché : forme analytique, plus rapide.")
    largeur: float = reglage(7.0, 2.5, 12.0, 0.1, "cm", "Largeur", "Largeur du sac au repos.", cote="H-1")
    hauteur: float = reglage(6.4, 2.5, 14.0, 0.1, "cm", "Hauteur", "Hauteur du sac au repos (avant pesanteur).", cote="H-2")
    profondeur: float = reglage(5.2, 2.0, 10.0, 0.1, "cm", "Profondeur", cote="H-3")
    testicule_longueur: float = reglage(
        4.4, 2.0, 6.5, 0.05, "cm", "Testicule : longueur", "Grand axe de chaque testicule (physique).", cote="H-4")
    testicule_diametre: float = reglage(
        2.9, 1.5, 4.5, 0.05, "cm", "Testicule : diamètre", "Petits axes de chaque testicule (physique).", cote="H-5")
    epaisseur_tissu: float = reglage(
        0.35, 0.1, 1.2, 0.01, "cm", "Épaisseur de la chair",
        "Peau, dartos et enveloppes entre le testicule et la surface ; rend aussi le sac plus "
        "raide en flexion (physique).", cote="H-14")
    contraction: float = reglage(
        0.2, 0.0, 1.0, 0.01, "", "Contraction du dartos",
        "0 : peau lâche et lisse ; 1 : peau rétractée, sac remonté et ridé (physique).")
    plenitude: float = reglage(
        0.3, 0.0, 1.0, 0.01, "", "Plénitude",
        "Volume de tissu sous-cutané : 0, la peau épouse les testicules ; 1, sac plein (physique). "
        "Avec la peau unique, c'est aussi la pression qui remplit le haut du sac sous la verge.")
    rides: float = reglage(
        0.5, 0.0, 1.0, 0.01, "", "Rides",
        "Plis transversaux au raphé, plus marqués là où la peau est comprimée (physique).")
    ecartement: float = reglage(
        0.62, 0.0, 0.85, 0.01, "", "Écartement des testicules",
        "Distance entre les deux lobes, en fraction de la demi-largeur.", cote="H-6")
    sillon: float = reglage(
        0.55, 0.0, 1.0, 0.01, "", "Marque du sillon médian",
        "0 : lobes fondus ; 1 : sillon médian marqué.", cote="H-12")
    asymetrie: float = reglage(
        0.4, -2.0, 2.0, 0.05, "cm", "Asymétrie verticale",
        "Positif : testicule gauche plus bas (cas le plus fréquent).", cote="H-7")
    relachement: float = reglage(
        0.5, 0.0, 1.0, 0.01, "", "Relâchement",
        "Effet de la pesanteur : le sac et les testicules descendent (cordons allongés).", cote="H-13")
    col: float = reglage(
        0.3, 0.0, 0.7, 0.01, "", "Resserrement du col",
        "Rétrécissement de la partie haute, vers l'attache.", cote="H-8")
    abaissement: float = reglage(0.3, -2.0, 6.0, 0.05, "cm", "Abaissement", cote="H-9")
    peau_unique: bool = interrupteur(
        True, "Peau unique verge-scrotum",
        "La peau du sac prolonge celle de la verge (dessous de la base et paroi sous la racine) : "
        "une seule nappe, sans couture, résolue comme un tissu. Décoché : deux pièces séparées.")
    coeur: bool = interrupteur(
        False, "Cœur physique (expérimental)",
        "La peau du sac est un objet physique : membrane presque inextensible, dartos qui la fronce "
        "en rides, testicules suspendus à leurs cordons, collisions avec la verge, le pubis et "
        "elle-même, pesanteur de la posture. Calculé au relâchement du curseur (carte graphique "
        "si disponible). Décoché : ancien modèle.")
    qualite: int = entier(
        1, 0, 2, "Qualité du calcul",
        "Cœur physique. 0 : brouillon (2 passes, rapide). 1 : normal (6 passes). 2 : fin (10 passes, "
        "deux fois plus de pas : plus long, équilibre plus précis).")
    attache_verge: float = reglage(
        1.2, 0.3, 4.0, 0.05, "cm", "Attache sous la verge",
        "Longueur de tige, depuis la racine, sur laquelle la peau du sac remonte (jonction "
        "péno-scrotale).", cote="H-11")
    avancee: float = reglage(0.0, -3.0, 4.0, 0.05, "cm", "Avancée", cote="H-10")


@dataclass
class Anatomie:
    TITRE: ClassVar[str] = "Anatomie interne"
    epaisseur_peau: float = reglage(
        0.20, 0.05, 0.6, 0.01, "cm", "Peau + dartos",
        aide="Épaisseur de la peau et du dartos (couche de glissement) au-dessus du fascia de Buck. "
             "Aucune mesure publiée trouvée : valeur d'hypothèse (1 à 3 mm).", cote="J-1")
    epaisseur_buck: float = reglage(
        0.05, 0.01, 0.2, 0.005, "cm", "Fascia de Buck",
        aide="Gaine dense qui entoure les trois corps érectiles, solidaire de l'albuginée.", cote="J-2")
    albuginee_dorsale: float = reglage(
        0.20, 0.03, 0.4, 0.005, "cm", "Albuginée : épaisseur dorsale",
        aide="Enveloppe des corps caverneux, côté dorsal et latéral (≈ 2,2 mm à 11 h sur cadavre).", cote="J-3")
    albuginee_ventrale: float = reglage(
        0.08, 0.03, 0.3, 0.005, "cm", "Albuginée : épaisseur ventrale",
        aide="Côté ventral, sous le corps spongieux, sans couche longitudinale (≈ 0,8 mm à 7 h).", cote="J-4")
    cloison: float = reglage(
        0.12, 0.02, 0.4, 0.01, "cm", "Cloison entre les corps caverneux",
        aide="Épaisseur du septum médian (issu de l'albuginée, incomplet vers l'avant).", cote="J-5")
    penetration_gland: float = reglage(
        0.35, 0.05, 0.7, 0.01, "× gland", "Pointes des corps caverneux dans le gland",
        aide="Jusqu'où les extrémités mousses des corps caverneux s'enfoncent sous le gland, en "
             "fraction de sa longueur, depuis le sommet de la couronne.", cote="J-7")
    longueur_racines: float = reglage(
        6.0, 2.0, 14.0, 0.1, "cm", "Longueur des racines (crura)",
        aide="Partie cachée des corps caverneux, sous l'arcade pubienne : à peu près aussi longue "
             "que la partie visible.", cote="J-8")
    ecart_racines: float = reglage(
        2.4, 0.5, 5.0, 0.05, "cm", "Écartement des racines",
        aide="Distance de chaque racine au plan médian à son extrémité (attache ischio-pubienne).", cote="J-9")
    bulbe_longueur: float = reglage(4.0, 1.5, 8.0, 0.1, "cm", "Bulbe : longueur", cote="J-10")
    bulbe_rayon: float = reglage(1.2, 0.4, 2.5, 0.05, "cm", "Bulbe : rayon", cote="J-11")
    uretre_largeur: float = reglage(
        0.5, 0.1, 1.2, 0.01, "cm", "Urètre : largeur de la fente",
        aide="Lumière collabée, en fente transversale dans la tige, verticale au méat.", cote="J-6")


@dataclass
class Maillage:
    TITRE: ClassVar[str] = "Résolution du maillage"
    resolution_angulaire: int = entier(
        128, 32, 512, "Points par section",
        "Nombre de points autour de chaque section (arrondi au multiple de 4).", pas=4)
    resolution_axiale: int = entier(
        260, 60, 1000, "Sections le long de l'axe",
        "Nombre de sections, réparties automatiquement selon la courbure du profil.", pas=10)
    resolution_scrotum: int = entier(
        40, 8, 128, "Subdivision du scrotum", "Subdivisions par face de la sphère cubique.", pas=2)


GROUPES = {
    "erection": Erection, "axe": AxeLongitudinal, "epaisseurs": Epaisseurs, "largeurs": Largeurs, "coupe": Coupe,
    "gland": Gland, "posture": Posture, "prepuce": Prepuce, "details": Details,
    "socle": Socle, "scrotum": Scrotum, "anatomie": Anatomie, "maillage": Maillage,
}


@dataclass
class Parametres:
    """Ensemble complet des paramètres du modèle, rangés par groupe."""
    erection: Erection = field(default_factory=Erection)
    axe: AxeLongitudinal = field(default_factory=AxeLongitudinal)
    epaisseurs: Epaisseurs = field(default_factory=Epaisseurs)
    largeurs: Largeurs = field(default_factory=Largeurs)
    coupe: Coupe = field(default_factory=Coupe)
    gland: Gland = field(default_factory=Gland)
    posture: Posture = field(default_factory=Posture)
    prepuce: Prepuce = field(default_factory=Prepuce)
    details: Details = field(default_factory=Details)
    socle: Socle = field(default_factory=Socle)
    scrotum: Scrotum = field(default_factory=Scrotum)
    anatomie: Anatomie = field(default_factory=Anatomie)
    maillage: Maillage = field(default_factory=Maillage)

    # ---------------------------------------------------------------- accès générique
    def lire(self, groupe: str, cle: str):
        return getattr(getattr(self, groupe), cle)

    def ecrire(self, groupe: str, cle: str, valeur) -> Any:
        """Écrit une valeur après conversion et bornage ; renvoie la valeur retenue."""
        meta = definition(groupe, cle)
        v = convertir(valeur, meta)
        setattr(getattr(self, groupe), cle, v)
        return v

    def copie(self) -> "Parametres":
        return copy.deepcopy(self)

    def vers_dict(self) -> dict:
        return {g: {f.name: getattr(getattr(self, g), f.name) for f in fields(GROUPES[g])}
                for g in GROUPES}

    @classmethod
    def depuis_dict(cls, donnees: dict) -> tuple["Parametres", list[str]]:
        """Construit des paramètres depuis un dict ; renvoie aussi la liste des remarques.

        Les clés inconnues sont ignorées, les valeurs manquantes prennent leur défaut et
        les valeurs hors bornes sont ramenées dans l'intervalle permis.
        """
        p, remarques = cls(), []
        for g, sous in (donnees or {}).items():
            if g not in GROUPES:
                remarques.append(_tr("Groupe inconnu ignoré : {g}", g=g))
                continue
            if not isinstance(sous, dict):
                remarques.append(_tr("Groupe mal formé ignoré : {g}", g=g))
                continue
            noms = {f.name for f in fields(GROUPES[g])}
            for cle, val in sous.items():
                if cle not in noms:
                    remarques.append(_tr("Réglage inconnu ignoré : {g}.{cle}", g=g, cle=cle))
                    continue
                try:
                    retenue = p.ecrire(g, cle, val)
                except (TypeError, ValueError):
                    remarques.append(_tr("Valeur illisible pour {g}.{cle} : {val}", g=g, cle=cle, val=repr(val)))
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool) and retenue != val \
                        and abs(float(retenue) - float(val)) > 1e-9:
                    remarques.append(_tr("{g}.{cle} = {val} hors bornes, ramené à {retenue}", g=g, cle=cle, val=val,
                                           retenue=retenue))
        return p, remarques


# =========================================================================== migration
def migrer_format_1(groupes: dict) -> tuple[dict, list[str]]:
    """Convertit des paramètres du format 1 (tige décrite par des circonférences) au format 2.

    Correspondances approchées :
      * longueur totale → L_p et L_i (la tige est partagée en 52 % / 48 %) ;
      * circonférence C et rapport largeur / hauteur k → section ovale de largeur w = 2a et de
        hauteur 2b, avec b = C / (π (1 + k)), a = k b, puis h_d = 0,435 × 2b, h_v = 0,565 × 2b ;
      * courbure dorso-ventrale Θ à la position x → θ_p = Θ (1 − x), θ_d = Θ x.
    """
    import math
    g = {k: dict(v) for k, v in (groupes or {}).items() if isinstance(v, dict)}
    tige = g.pop("tige", {})
    gland = g.get("gland", {})
    posture = g.get("posture", {})
    socle = g.get("socle", {})
    remarques = [_tr("Fichier au format 1 converti à la paramétrisation du schéma (valeurs approchées).")]

    L = float(tige.get("longueur", 14.0))
    Lg = float(gland.get("longueur", 3.4))
    f = float(socle.get("rayon_raccord", 0.9)) if socle.get("present", True) else 0.4
    Lc = 1.0
    tige_seule = max(L - Lg - Lc - f, 2.0)
    g["axe"] = {"longueur_proximale": 0.52 * tige_seule, "longueur_intermediaire": 0.48 * tige_seule,
                "longueur_precoronale": Lc}
    theta = float(posture.pop("courbure_dorsale", 0.0))
    x = float(posture.pop("position_courbure", 0.5))
    posture.pop("etendue_courbure", None)
    g["axe"]["flexion_proximale"] = theta * (1.0 - x)
    g["axe"]["flexion_distale"] = theta * x

    k = float(tige.get("rapport_largeur_hauteur", 1.08))
    ep, la = {}, {}
    for ancien, nom in (("circonference_base", "proximale"), ("circonference_milieu", "intermediaire"),
                        ("circonference_distale", "distale")):
        C = float(tige.get(ancien, 12.0))
        b = C / (math.pi * (1.0 + k))
        ep[f"dorsale_{nom}"] = 0.435 * 2 * b
        ep[f"ventrale_{nom}"] = 0.565 * 2 * b
        la[nom] = 2 * k * b
    g["epaisseurs"], g["largeurs"] = ep, la
    g["coupe"] = {c: tige[c] for c in ("aplatissement_dorsal", "sillon_dorsal", "sillons_ventraux") if c in tige}
    # corps spongieux proportionné à la plus petite épaisseur ventrale (sans saillie)
    hv_min = min(v for c, v in ep.items() if c.startswith("ventrale"))
    g["coupe"].update(decalage_spongieux=0.645 * hv_min, rayon_spongieux=0.30 * hv_min)
    if gland:
        noms = {f.name for f in fields(Gland)}
        g["gland"] = {c: v for c, v in gland.items() if c in noms}
    if posture:
        g["posture"] = posture
    return g, remarques


def migrer_format_2(groupes: dict) -> tuple[dict, list[str]]:
    """Format 2 → 3 : veines décrites par un nombre de trajets → réseau ramifié."""
    g = {k: dict(v) for k, v in (groupes or {}).items() if isinstance(v, dict)}
    d = g.get("details")
    rq = []
    if d and ("veines_nombre" in d or "veines_largeur" in d):
        n = int(d.pop("veines_nombre", 2))
        d["veines"] = n > 0
        d["veines_laterales"] = max(0, min(4, n - 2))
        if "veines_largeur" in d:
            d["veines_calibre"] = float(d.pop("veines_largeur")) * 1.2
        rq.append(_tr("Veines de l'ancien format converties en réseau ramifié."))
    return g, rq


# =========================================================================== métadonnées
def _meta(groupe, f) -> dict:
    """Métadonnées d'un champ, libellé, aide et unité dans la langue de l'interface."""
    from .i18n import tr_reglage, tr_unite
    m = dict(f.metadata, nom=f.name, defaut=f.default)
    m["libelle"], m["aide"] = tr_reglage(groupe, f.name, m.get("libelle", ""), m.get("aide", ""))
    if m.get("unite"):
        m["unite"] = tr_unite(m["unite"])
    return m


def definition(groupe: str, cle: str) -> dict:
    for f in fields(GROUPES[groupe]):
        if f.name == cle:
            return _meta(groupe, f)
    raise KeyError(f"{groupe}.{cle}")


def definitions(groupe: str) -> list[dict]:
    """Liste ordonnée des définitions d'un groupe (pour l'interface)."""
    return [_meta(groupe, f) for f in fields(GROUPES[groupe])]


def titre_groupe(groupe: str) -> str:
    """Titre d'un groupe dans la langue de l'interface."""
    from .i18n import tr
    return tr(GROUPES[groupe].TITRE)


def convertir(valeur, meta: dict):
    t = meta["type"]
    if t == "bool":
        if isinstance(valeur, str):
            return valeur.strip().lower() in ("1", "true", "vrai", "oui", "yes")
        return bool(valeur)
    v = float(valeur)
    if v != v:  # NaN
        raise ValueError("NaN")
    v = min(max(v, meta["mini"]), meta["maxi"])
    return int(round(v)) if t == "int" else v
