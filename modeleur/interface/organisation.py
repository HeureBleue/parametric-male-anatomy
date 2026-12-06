"""Rangement des réglages dans l'interface : familles, onglets, puis sections repliables.

Deux familles d'onglets (FAMILLES) : la forme du corps, puis la peau et sa physique. La
troisième famille de la colonne de gauche, « Apparence », est le panneau de rendu.

Les groupes de `parametres.py` restent ceux des fichiers JSON (compatibilité) ; ici on
les présente par partie du corps, en découpant les groupes trop longs (gland, scrotum,
prépuce) en sections courtes. Chaque réglage apparaît exactement une fois.
"""
from __future__ import annotations

from .. import parametres as P

# (titre de l'onglet, infobulle, [(titre de la section, ouverte par défaut, [(groupe, clé), ...])])
ONGLETS = [
    ("Posture", "Érection, élévation, courbures et torsion (planche G)", [
        ("Érection", True, [
            ("erection", "taux"), ("erection", "rapport_longueur"), ("erection", "rapport_circonference"),
            ("erection", "rapport_gland"), ("erection", "tonus")]),
        ("Orientation", True, [
            ("posture", "elevation"), ("posture", "raccord_elevation"), ("posture", "azimut")]),
        ("Courbure latérale et torsion", True, [
            ("posture", "courbure_laterale"), ("posture", "position_courbure_laterale"),
            ("posture", "etendue_courbure_laterale"), ("posture", "torsion")]),
    ]),
    ("Tige", "Longueurs, épaisseurs, largeurs et coupe de la tige (planches A, B et C)", [
        ("A · Axe longitudinal et flexions", True, [
            ("axe", "longueur_proximale"), ("axe", "longueur_intermediaire"), ("axe", "longueur_precoronale"),
            ("axe", "flexion_proximale"), ("axe", "flexion_distale")]),
        ("A · Épaisseurs dorsales et ventrales", True, [
            ("epaisseurs", "dorsale_proximale"), ("epaisseurs", "ventrale_proximale"),
            ("epaisseurs", "dorsale_intermediaire"), ("epaisseurs", "ventrale_intermediaire"),
            ("epaisseurs", "dorsale_distale"), ("epaisseurs", "ventrale_distale")]),
        ("B · Largeurs (vue du dessus)", True, [
            ("largeurs", "proximale"), ("largeurs", "intermediaire"), ("largeurs", "distale")]),
        ("C · Coupe transversale", False, [
            ("coupe", "arrondi_section"), ("coupe", "decalage_spongieux"), ("coupe", "rayon_spongieux"),
            ("coupe", "aplatissement_dorsal"), ("coupe", "sillon_dorsal"), ("coupe", "sillons_ventraux"),
            ("details", "raphe")]),
    ]),
    ("Gland", "Profil du gland, couronne, frein et méat (planches A, D et E)", [
        ("Profil du gland", True, [
            ("gland", "longueur"), ("gland", "rayon_coronal"), ("gland", "rayon_apical"),
            ("gland", "abaissement_apical"), ("gland", "creux_dorsal")]),
        ("Couronne et sillon", True, [
            ("gland", "saillie_couronne"), ("gland", "obliquite_couronne"),
            ("gland", "profondeur_sillon"), ("gland", "largeur_sillon")]),
        ("Dessous : frein et V ventral", True, [
            ("gland", "encoche_frein"), ("gland", "largeur_encoche"), ("gland", "v_frein"), ("gland", "frein")]),
        ("Méat", False, [
            ("gland", "meat_longueur"), ("gland", "meat_largeur"), ("gland", "meat_profondeur"),
            ("gland", "meat_decalage")]),
    ]),
    ("Scrotum", "Sac, testicules et socle pubien (planches H et I)", [
        ("Sac", True, [
            ("scrotum", "present"), ("scrotum", "largeur"), ("scrotum", "hauteur"), ("scrotum", "profondeur"),
            ("scrotum", "col"), ("scrotum", "abaissement"), ("scrotum", "avancee")]),
        ("Testicules", True, [
            ("scrotum", "testicule_longueur"), ("scrotum", "testicule_diametre"), ("scrotum", "ecartement"),
            ("scrotum", "asymetrie")]),
        ("Peau et tissu", True, [
            ("scrotum", "rides")]),
        ("Socle pubien", False, [
            ("socle", "present"), ("socle", "rayon_raccord"), ("socle", "demi_largeur"),
            ("socle", "hauteur_haut"), ("socle", "hauteur_bas"), ("socle", "epaisseur"),
            ("socle", "bombement"), ("socle", "recul_perinee"), ("socle", "ecart_cuisses"),
            ("socle", "pli_aine"), ("socle", "arrondi"), ("socle", "coussinet")]),
    ]),
    ("Interne", "Anatomie interne et finesse du maillage (planche J)", [
        ("Enveloppes", True, [
            ("anatomie", "epaisseur_peau"), ("anatomie", "epaisseur_buck"), ("anatomie", "albuginee_dorsale"),
            ("anatomie", "albuginee_ventrale"), ("anatomie", "cloison"), ("anatomie", "uretre_largeur")]),
        ("Corps érectiles", True, [
            ("anatomie", "penetration_gland"), ("anatomie", "longueur_racines"), ("anatomie", "ecart_racines"),
            ("anatomie", "bulbe_longueur"), ("anatomie", "bulbe_rayon")]),
        ("Résolution du maillage", False, [
            ("maillage", "resolution_angulaire"), ("maillage", "resolution_axiale"),
            ("maillage", "resolution_scrotum")]),
    ]),
    ("Prépuce", "Prépuce couvrant et rétracté (planche F)", [
        ("Prépuce", True, [
            ("prepuce", "present"), ("prepuce", "ouverture"),
            ("prepuce", "couverture"),
            ("prepuce", "manipulation"), ("prepuce", "epaisseur"),
            ("prepuce", "debord"), ("prepuce", "forme_bout"), ("prepuce", "orifice")]),
        ("Prépuce rétracté", True, [
            ("prepuce", "pli"), ("prepuce", "recul"), ("prepuce", "pans_frein"), ("prepuce", "relief_bord")]),
    ]),
    ("Veines", "Veines superficielles de la verge", [
        ("Veines superficielles", True, [
            ("details", "veines"), ("details", "veines_dorsale_double"), ("details", "veines_laterales"),
            ("details", "veines_ramification"), ("details", "veines_etalement"), ("details", "veines_calibre"),
            ("details", "veines_saillie"), ("details", "veines_profondeur"), ("details", "veines_sinuosite"),
            ("details", "veines_graine")]),
    ]),
    ("Physique", "Cœur physique, posture du corps et tissus du sac", [
        ("Cœur physique", True, [
            ("scrotum", "coeur"), ("scrotum", "qualite")]),
        ("Posture du corps", True, [
            ("posture", "gravite_inclinaison"), ("posture", "gravite_roulis")]),
        ("Tissus du sac", True, [
            ("scrotum", "contraction"), ("scrotum", "plenitude"), ("scrotum", "sillon"),
            ("scrotum", "epaisseur_tissu"), ("scrotum", "relachement"), ("scrotum", "attache_verge")]),
        ("Ancien modèle", False, [
            ("scrotum", "physique"), ("scrotum", "peau_unique"), ("erection", "couplage"),
            ("prepuce", "physique"), ("erection", "souplesse_peau"), ("erection", "plis_peau"),
            ("prepuce", "peau_continue"), ("prepuce", "longueur_peau")]),
    ]),
]

# Familles d'onglets de la colonne de gauche : (titre, infobulle, titres des onglets de ONGLETS).
FAMILLES = [
    ("Forme", "Forme du corps : posture, tige, gland, scrotum et anatomie interne",
     ["Posture", "Tige", "Gland", "Scrotum", "Interne"]),
    ("Peau & physique", "Prépuce, veines, peau simulée par le cœur physique et couleurs de peau",
     ["Prépuce", "Veines", "Physique"]),
]


def toutes_les_cles():
    return [(g, c) for _, _, sections in ONGLETS for _, _, cles in sections for g, c in cles]


def verifier():
    """Chaque réglage de `parametres.py` est rangé une fois et une seule."""
    rangees = toutes_les_cles()
    attendues = [(g, m["nom"]) for g in P.GROUPES for m in P.definitions(g)]
    manquantes = sorted(set(attendues) - set(rangees))
    en_trop = sorted(set(rangees) - set(attendues))
    doublons = sorted({k for k in rangees if rangees.count(k) > 1})
    return manquantes, en_trop, doublons


# Réglages sans effet quand le cœur physique est actif (grisés dans le panneau).
SANS_EFFET_AVEC_COEUR = [("scrotum", "rides"), ("erection", "couplage"),
                         # ancien raccord verge-scrotum : le cœur fait déjà une peau unique
                         ("prepuce", "peau_continue"), ("prepuce", "longueur_peau"),
                         # prépuce : formes du modèle géométrique (la peau simulée les remplace)
                         ("prepuce", "forme_bout"), ("prepuce", "orifice"), ("prepuce", "pli"),
                         ("prepuce", "recul"), ("prepuce", "pans_frein"), ("prepuce", "relief_bord")]
# Réglages que le cœur physique comprend déjà (grisés, valeur laissée telle quelle).
INCLUS_DANS_COEUR = [("prepuce", "physique")]
# Réglages dont le cœur a besoin : cochés d'office et grisés.
REQUIS_PAR_COEUR = [("scrotum", "physique"), ("scrotum", "peau_unique")]
# Postures du corps : (libellé, inclinaison, roulis) en degrés.
POSTURES = [("Debout", 0.0, 0.0), ("Sur le dos", 90.0, 0.0), ("Sur le ventre", -90.0, 0.0),
            ("Côté gauche", 0.0, 90.0), ("Côté droit", 0.0, -90.0)]
