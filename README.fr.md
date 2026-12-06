# Modeleur paramétrique d’anatomie masculine

*[English version](README.md)*

Application de bureau locale qui construit un modèle anatomique 3D du pénis humain, du scrotum et
du socle pubien, entièrement piloté par des paramètres géométriques (longueurs, épaisseurs,
angles, rayons…). Chaque curseur met le maillage à jour en direct ; le modèle se mesure, se compare
à des objets du quotidien, s'enregistre et s'exporte en maillage (OBJ / STL) ou en images (rendu,
profondeur, normales, masque).

> **Avertissement sur le contenu.** Le projet modélise l'anatomie génitale masculine adulte, de
> façon clinique et géométrique (pas de photographies en texture, pas de scènes explicites). Il
> s'adresse à l'enseignement de l'anatomie, à la modélisation 3D, à l'art et au travail de
> référence, et à un public adulte.

Python · PySide6 (Qt 6) · PyVista / VTK · NumPy / SciPy · Numba. Aucun accès réseau, aucun compte,
aucune télémétrie : tout s'exécute et reste sur votre ordinateur.

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Configuration requise](#configuration-requise)
- [Installation](#installation)
- [Prise en main](#prise-en-main)
- [Utilisation](#utilisation)
- [Paramètres et schéma](#paramètres-et-schéma)
- [Formats de fichiers](#formats-de-fichiers)
- [Repère et unités](#repère-et-unités)
- [Fonctionnement du code](#fonctionnement-du-code)
- [Construction géométrique (les maths)](#construction-géométrique-les-maths)
- [Tests, performances et stabilité](#tests-performances-et-stabilité)
- [Limites connues](#limites-connues)
- [Dépannage](#dépannage)
- [Licence](#licence)

## Fonctionnalités

**Modélisation**
- 117 réglages en six onglets (Tige, Gland, Peau, Posture, Scrotum, Interne), qui suivent un
  schéma géométrique coté : 18 cotes de base (`L_p`, `h_d,p`, `w_i`, `R_c`…) plus le gland, le
  prépuce, la posture, les veines, le scrotum et les détails du socle.
- Maillage lisse, fermé et orienté (surfaces C², sans couture), reconstruit en 0,1 s environ.
- Scrotum simulé : deux testicules dans une membrane de peau à l'équilibre sous la pesanteur ;
  peau unique et continue entre verge et scrotum.
- Réseau veineux ramifié (arbre aléatoire mais reproductible, loi de Murray), visible en relief et
  en teinte.
- Érection partielle de 0 à 120 %, fondée sur la physique : pression, paroi qui se verrouille,
  poutre sous la pesanteur, glissement et plis de la peau.
- Anatomie interne : corps caverneux, albuginée, corps spongieux, urètre, fascia de Buck, racines,
  bulbe, vaisseaux ; peau translucide, coupes sagittale et transversale.

**Confort de travail**
- Recherche par nom, notation (`h_d,p`) ou repère de planche (`D-3`) ; dix planches cotées qui
  suivent le réglage survolé ; un clic sur une cote mène à son curseur.
- Annuler / rétablir pour tout ; ↺ par curseur et par section ; **cadenas** et épingle
  **« défaut pour ce modèle »** par section.
- Zones de couleur de la peau (tige, bande sous la couronne, raphé, gland, couronne, frein, méat,
  scrotum, creux des plis…) indépendantes des parties du modèle, emplacements de couleur numérotés
  et un curseur dégradé ↔ coupure franche pour chaque jonction.
- Galerie de favoris avec vignettes ; sept préréglages ; prénom tiré au hasard pour un nouveau
  modèle.
- Barre des vues (face, 3/4, profils, dessus, dessous, gros plans), image de référence (plan 3D ou
  arrière-plan), règle de mesure.
- Comparaison de taille : une canette, une bouteille, une feuille A4 graduée, une banane… à côté du
  modèle, et rapports à des repères courants (« 0,73 × une main adulte »).
- Mesures : longueur à la règle (protocole clinique), longueur os pressé, circonférences,
  largeurs, volume, aires, bilan de qualité du maillage.

**Rendu et export**
- Rendu de peau réaliste (diffusion sous la surface approchée, reflets de Fresnel, muqueuse
  humide, pores et ridules procéduraux), préréglages de peau, plusieurs éclairages, occlusion
  ambiante, PBR.
- Textures de peau (couleur, rugosité, relief) sur la verge, le feuillet interne, le sac et le
  gland, collées à la peau : elles suivent le prépuce quand il glisse. 48 carnations, de l'ivoire
  à l'ébène profond, en quatre sous-tons.
- Exports : OBJ (UV, normales) et STL binaire, en cm ou en mm pour l'impression 3D ; rendus PNG
  plus profondeur (8 et 16 bits), normales et masques de silhouette, alignés au pixel.

**Interface**
- Anglais ou français ; thème sombre ou clair ; taille du texte et échelle de l'interface réglables
  (écrans haute densité).
- Fichiers de réglages en JSON, lisibles à la main et stables d'une version à l'autre (les anciens
  formats sont convertis au chargement).

## Configuration requise

| | Minimum | Conseillé |
|---|---|---|
| Système | Windows 10/11 64 bits, macOS 12+, Linux (x86-64 ou ARM64) | — |
| Python | 3.11 | 3.13 (version du développement et des tests) |
| Graphisme | OpenGL 3.2 (toute carte ou puce graphique de moins de 10 ans environ) | Carte dédiée ou puce intégrée récente |
| Mémoire | 4 Go | 8 Go |
| Processeur | 2 cœurs | 4 cœurs ou plus (la peau unique est calculée en parallèle) |
| Disque | ≈ 1,5 Go (surtout Qt et VTK dans l'environnement virtuel) | — |

Le développement et les tests se font sous Windows 11. macOS et Linux utilisent le même code et les
mêmes bibliothèques, portables, mais n'ont pas encore été essayés : les retours sont bienvenus.

Les machines virtuelles, les sessions de bureau à distance et les très vieux chipsets Intel
n'offrent parfois qu'un OpenGL ancien : la vue 3D reste alors noire ou le programme s'arrête au
démarrage (voir [Dépannage](#dépannage)).

## Installation

Il faut **Python** ([python.org](https://www.python.org/downloads/) ; sous Windows, cocher
« Add python.exe to PATH ») et le dossier du projet (télécharger le ZIP depuis la page du dépôt et
le décompresser, ou le récupérer avec `git clone`). Ouvrir ensuite un terminal **dans le dossier du
projet**.

**Windows** (PowerShell) :

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux** :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Sous Linux, Qt a aussi besoin de quelques bibliothèques du système. Sous Debian / Ubuntu :

```bash
sudo apt install libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 \
                 libxcb-shape0 libxcb-xinerama0 libxrender1
```

L'installation télécharge environ 600 Mo et prend quelques minutes. Rien n'est installé en dehors
du dossier `.venv` : supprimer le dossier du projet efface tout.

## Prise en main

**Lancement**

- Windows : double-cliquer sur `MODELEUR_3D.bat` (sans console ; `MODELEUR_3D.bat console` pour la garder), ou `.venv\Scripts\python.exe -m modeleur`. `CREER_RACCOURCI.bat` crée un raccourci « Modeleur 3D » avec l'icône de l'application (`CREER_RACCOURCI.bat bureau` : aussi sur le Bureau).
- macOS / Linux : `.venv/bin/python -m modeleur`

On peut donner un fichier de réglages en ligne de commande :
`python -m modeleur prereglages/05_repos_prepuce_couvrant.json`.

Le tout premier lancement est un peu plus long (jusqu'à une minute) : Numba compile une fois le
solveur de la peau et le garde en cache.

**Visite en cinq minutes**

1. Tourner le modèle avec le bouton gauche de la souris, zoomer à la molette ; essayer les boutons de
   **Vue** (Face, 3/4, Côté…) en haut (en anglais : View, Front, 3/4, Side…).
2. Déplacer un curseur du panneau de gauche, par exemple *Tige › Longueur intermédiaire*. L'onglet
   **Schémas** (à droite) montre la cote survolée.
3. Ouvrir **Fichier › Préréglages** pour charger une configuration toute faite ; **Ctrl+Z** rend la
   précédente.
4. Choisir un objet dans **Objet ▾** pour juger la taille, et lire le panneau **Mesures**.
5. **Ctrl+D** ajoute le modèle aux favoris ; **Ctrl+S** l'enregistre en JSON ; **Ctrl+E** exporte
   le maillage, **Ctrl+Maj+E** les images.

L'interface est **en anglais par défaut** ; le français se choisit dans l'onglet
**Settings → Language** (« Réglages → Langue »), puis « Restart now » relance le programme dans la
nouvelle langue.

Fichiers créés à côté du programme : `config.ini` (préférences), `journal.log` (journal
d'exécution, utile pour signaler un problème) et `favoris/` (vos favoris). Aucun n'est partagé ni
envoyé nulle part.

## Utilisation

| Zone | Contenu |
|---|---|
| Panneau gauche | Tous les paramètres du modèle, en six onglets (Tige, Gland, Peau, Posture, Scrotum, Interne) découpés en sections courtes et repliables. La notation du schéma (`h_d,p`, `R_c`…) ou le repère de la planche (`D-3`) est affiché en bleu à côté de chaque nom. La recherche accepte un nom, une notation ou un repère et indique le nombre de résultats par onglet. Chaque curseur a un champ numérique et un bouton ↺ (valeur par défaut) ; le ↺ de l'en-tête remet toute la section à ses valeurs par défaut (annulable). Chaque en-tête de section a aussi un **cadenas** qui bloque tous ses réglages, et une **épingle** qui retient les valeurs actuelles de la section comme *défaut de ce modèle* : ↺ (section ou curseur) y revient ensuite ; le menu de l'épingle propose « Remettre aux valeurs d'origine » et « Oublier le défaut de ce modèle ». Fichier › Nouveau rend toujours les défauts d'origine. Défauts du modèle et verrous sont enregistrés avec le modèle (fichier JSON et favoris). L'infobulle donne le repère du schéma et l'explication. |
| Onglet Favoris | À côté des paramètres. « ★ Ajouter le modèle actuel » (Ctrl+D) enregistre les paramètres, la couleur de peau et une vignette de la vue sous un nom. Galerie avec vignette, nom et longueur à la règle (infobulle : date et mesures), recherche par nom. Double-clic ou Charger : recharge le modèle (annulable par Ctrl+Z), avec ou sans sa couleur de peau. Renommer, Mettre à jour (remplace par le modèle actuel), Supprimer, Ouvrir le dossier. |
| Onglet Réglages | À côté des Favoris. Réglages de l'application, enregistrés dans `config.ini` : langue de l'interface (anglais ou français, au redémarrage), thème sombre ou clair et taille du texte (appliqués tout de suite), échelle de l'interface 100–200 % pour les écrans à haute densité (au redémarrage), aperçu allégé pendant le glissement, schémas qui suivent le réglage survolé, confirmation avant d'abandonner des modifications, et un bouton qui remet les panneaux à leur place d'origine. |
| Onglet Schémas | À côté du Rendu et des Mesures. Dix planches cotées, dessinées avec les valeurs actuelles : A vue latérale, B vue du dessus, C coupe transversale, D gland de profil, E dessous du gland et méat, F prépuce, G posture, H scrotum, I socle pubien, J anatomie interne. Au survol d'un réglage dans le panneau gauche, la planche correspondante s'affiche et la cote passe en orange. Un clic sur une cote ou une ligne de la légende va au curseur. |
| Barre des vues | Vue : Face, 3/4, Côté, Dessus, Dessous, et « Plus ▾ » : trois-quarts gauche, profil gauche, contre-plongée, plongée, trois-quarts arrière, gros plans du gland, du dessous du gland (frein, V), du méat et du scrotum. Bouton Scrotum (afficher / masquer, annulable). Bouton Règle (règle de mesure posée sur le dos). Bouton Anatomie (organes internes) et bouton Coupe (coupe sagittale). |
| Vue centrale | Rotation : clic gauche. Déplacement : Maj + clic gauche, ou clic milieu. Zoom : molette ou clic droit. Le panneau **Rotation X Y Z ⟲** du coin supérieur gauche bloque des axes de rotation (axes du monde) : X et Y libres (défaut) = platine, l'horizon reste droit et le modèle ne passe jamais à l'envers ; X, Y et Z = rotation libre ; un seul axe = rotation dans le plan perpendiculaire (Z seul : plan Oxy). ⟲ redresse la vue. Le choix est mémorisé. Pendant la rotation, le nombre d'images est limité à 60 par seconde et l'occlusion ambiante suspendue, pour ménager la carte graphique. |
| Panneau Rendu | Affichage (surface, filaire, arêtes, couleurs par région / courbure / normales, lignes de sections et méridiens, silhouette, axe longitudinal, plans de référence et constructions du schéma, grille, règle de 10 cm, règle de mesure dorsale, coupe sagittale), Matériau (préréglages de peau, carnation, couleurs, textures de peau : grain de couleur, rugosité, relief, taille du grain ; variations de pigmentation, teinte des veines, éclairage de peau : diffusion, velouté, pores et ridules ; Phong ou PBR), Éclairage (Studio, Face, Rasante, Contre-jour, Kit VTK, occlusion ambiante), Référence (image en plan 3D ou en arrière-plan), Caméra (parallèle / perspective, angle de vue), Comparer (voir ci-dessous). |
| Onglet Couleurs | Rendu › Couleurs. La peau est partagée en zones indépendantes des parties du modèle (`donnees/zones_couleur.json`) : pubis et socle, tige, bande sous la couronne (cicatrice de circoncision, reste de muqueuse), gland, couronne, frein, méat, scrotum, creux des plis du scrotum, raphé. Les zones sont peintes de bas en haut, chacune par-dessus les précédentes. **Emplacements de couleur** « Couleur de peau n°1… » : 1 à 3 sont les couleurs Peau, Gland et Scrotum du matériau ; le n°4 (plis du scrotum) suit la couleur du scrotum tant qu'on n'en a pas choisi (↺ l'y ramène) ; « Ajouter un emplacement » en crée d'autres. Chaque zone prend un emplacement, ou « Couleur du dessous » (elle ne change alors rien), et a un curseur de **netteté** pour sa jonction avec ce qu'elle recouvre : 0 % long dégradé, 100 % coupure franche. Survoler une zone la surligne en 3D ; « Afficher les zones » peint chacune d'une couleur repère. Enregistré avec le matériau (fichiers, favoris). |
| Comparaison de taille | Onglet Rendu › Comparer, ou menu **Objet ▾** de la barre des vues. Pose un objet familier à côté du modèle, couché le long de la verge ou debout sur le sol : canette de soda 33 cl, bouteille d'eau 50 cl (translucide), feuille A4 graduée au centimètre, carte bancaire, smartphone, stylo à bille, banane, balle de tennis, œuf de poule, pièce de 1 €. L'onglet liste les rapports du modèle à des repères courants, du plus proche au plus éloigné, pour la longueur à la règle (main adulte, avant-bras, empan, pied, majeur, pouce, feuille A4…), la circonférence (poignet, canette, balle de tennis, pouce), la largeur (paume, canette, pouce) et le volume (canette, bouteille, balle de tennis, œuf) : par exemple 0,73 × une main adulte. Quand un objet est choisi, les rapports avec cet objet viennent en tête. Les valeurs sont des moyennes d'adultes arrondies et des formats normalisés : un ordre de grandeur, pas une mesure précise. L'objet est enregistré avec l'état de la scène. |
| Panneau Mesures | En tête, la longueur mesurée à la règle et la longueur os pressé. Puis les cotes du schéma mesurées sur le modèle (h_d, h_v et w dans chaque plan, angles entre plans), circonférences, longueurs, volume, aires, recalculés à chaque changement ; bouton d'analyse de la qualité du maillage. |
| Barre d'état | Nombre de sommets et de faces, temps de construction et d'affichage, alertes (auto-intersection possible, etc.). |

Raccourcis :

| Touche | Action |
|---|---|
| Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Maj+S | Nouveau, ouvrir, enregistrer, enregistrer sous (JSON) |
| Ctrl+Z / Ctrl+Y | Annuler / rétablir (les petits mouvements d'un même curseur sont fusionnés) |
| Ctrl+D | Ajouter le modèle actuel aux favoris |
| Ctrl+1 … Ctrl+7 | Vues face, trois-quarts, profil droit, profil gauche, dessus, dessous, contre-plongée |
| Ctrl+Maj+2 / 3 / 7 | Trois-quarts gauche, trois-quarts arrière, plongée |
| Ctrl+8 / Ctrl+9 / Ctrl+Maj+9 / Ctrl+0 | Gros plans : gland, dessous du gland, méat, scrotum |
| Ctrl+I | Importer une image de référence |
| Ctrl+E | Exporter le maillage (OBJ / STL) |
| Ctrl+Maj+E | Exporter des images (rendu, profondeur, normales, masque) |
| Ctrl+P | Capture rapide de la vue |

Un fichier JSON glissé sur la fenêtre est ouvert. Une image glissée devient l'image de référence.
Le menu Fichier › Préréglages propose sept configurations prêtes, tirées du dossier `prereglages/`.

Dans **Scrotum**, l'option **Peau unique verge-scrotum** (cochée par défaut) fait du sac le
prolongement de la peau de la verge : une seule nappe fermée, sans couture, voir
« Peau unique » plus bas. **Attache sous la verge** règle sur quelle longueur de tige la peau du
sac remonte.

Dans **Prépuce**, l’ancienne option **Ancien raccord + peau disponible (expérimental)** soude le
sac à la racine par un congé voxelisé (seulement si la peau unique est décochée). Elle est
désactivée par défaut.
**Longueur de peau disponible** règle une longueur de référence en centimètres. Garder
cette valeur fixe et raccourcir les segments de la tige permet de voir le prépuce avancer
et les plis apparaître. L’épaisseur du prépuce borne le relief des plis.
Le calcul est statique et paramétrique. Le raccord utilise une triangulation et peut ralentir
les mises à jour. Si la jonction échoue, la barre d’état le signale et les pièces séparées
sont affichées. Décocher l’option rétablit le modèle classique.

Pendant qu'un curseur est déplacé, le modèle est reconstruit à demi-résolution si la reconstruction
complète dépasse 25 ms. Le modèle complet est rétabli au relâchement (Édition › Aperçu allégé).

## Paramètres et schéma

La géométrie de base reprend le schéma de paramétrisation géométrique : son vocabulaire, ses
notations et ses 18 cotes. Indices : p = proximal, i = intermédiaire, d = distal. Pour h, le premier
indice est d = dorsal ou v = ventral.

| Groupe | Cotes du schéma | Rôle |
|---|---|---|
| A · Axe longitudinal et flexions | L_p, L_i, L_c, θ_p, θ_d | Position des plans proximal, intermédiaire et pré-coronal, puis de la couronne ; angles de flexion sagittale entre plans successifs |
| A · Épaisseurs | h_d,p, h_v,p, h_d,i, h_v,i, h_d,d, h_v,d | Distances de l'axe aux surfaces dorsale et ventrale, dans chaque plan |
| B · Largeurs | w_p, w_i, w_d | Largeur totale dans chaque plan, au niveau de l'axe |
| C · Coupe transversale | δ_s, R_s | Corps spongieux : décalage ventral de son centre et rayon |
| A · Gland | R_c, R_a | Rayon coronal dorsal et rayon de la sphère apicale |

Les autres réglages complètent la géométrie de base ; ils sont cotés sur les planches D à J de
l'onglet Schémas (repère affiché à côté de leur nom) :

- gland : longueur, saillie et obliquité de la couronne, sillon, encoche, frein, méat ;
- coupe : aplatissement dorsal, sillons et curseur **Arrondi de la section**. De 0 à 100 %,
  ce dernier arrondit progressivement la silhouette de face de la tige et de la couronne.
  La largeur et les épaisseurs dorsale et ventrale déterminent les proportions de l’ovale ;
- posture : élévation à la racine, orientation et courbure latérales, torsion.

Le prépuce, le scrotum, le socle et les détails de surface sont rebranchés sur cette base.

- Scrotum : « Afficher le scrotum » le montre ou le masque ; « Physique du tissu » choisit entre le
  sac simulé (deux testicules dans une peau soumise à la pesanteur) et l'ancienne forme analytique,
  instantanée.
- Veines : interrupteur, veine dorsale dédoublée (variante), graine, nombre de troncs latéraux,
  ramification, étalement, calibre, saillie, profondeur sous la peau, sinuosité.
- Socle : « Coussinet graisseux pubien » ne change pas la forme ; il sert à la longueur os pressé.

- Le plan proximal est placé à la fin du congé de raccord avec le pubis (a = rayon du raccord).
  Sans socle, il est placé au départ du fond arrondi.
- L'élévation à la racine (posture) s'ajoute à θ_p. Avec une élévation nulle, l'angle entre les
  plans proximal et intermédiaire vaut exactement θ_p.
- Les mesures de h_d sont prises hors sillon dorsal. Le raphé et les veines, ajoutés par
  déplacement, ne sont pas comptés.
- Option Affichage › Plans de référence et constructions du schéma :
  - en rouge, les trois plans et leurs noms ;
  - en bleu, l'axe longitudinal, l'axe du corps spongieux et la ligne de la couronne ;
  - dans chaque plan, les corps caverneux, le corps spongieux et l'urètre.

  Avec une opacité réduite ou la coupe sagittale, ces constructions sont visibles à l'intérieur.

## Formats de fichiers

**Paramètres (JSON)**

```json
{
  "format": "modeleur3d-parametres", "version": 3, "application": "1.0.0", "date": "…",
  "parametres": { "axe": { "longueur_proximale": 4.5, "…": 0 }, "epaisseurs": { }, "…": { } },
  "scene": { "affichage": { }, "materiau": { }, "eclairage": { }, "camera": { } }
}
```

- Au chargement, chaque valeur est convertie et ramenée dans ses bornes. Une clé inconnue est ignorée
  et signalée.
- Un simple dictionnaire `{ "axe": {…}, … }` est aussi accepté.
- Les fichiers du format 1 (tige décrite par trois circonférences) sont convertis au chargement.
  La conversion est approchée et signalée par une remarque.
- Format 2 → 3 : l'ancien nombre de veines devient le réseau ramifié (veines activées si le nombre
  est positif, troncs latéraux = nombre − 2), et l'ancienne largeur devient le calibre (× 1,2).
- L'écriture est atomique : fichier temporaire, puis remplacement.

**Favoris** : dossier `favoris/` du programme. Chaque favori est un fichier de paramètres
ordinaire `fav_<nom>_<date>.json` (il s'ouvre aussi par Fichier › Ouvrir), plus son nom, sa
couleur de peau et quelques mesures, et une vignette `fav_<nom>_<date>.png`. Sans nom saisi, le
favori reçoit un prénom tiré au hasard (pas déjà pris si possible). Renommer ne change que le
nom dans le JSON.

**Prénoms** : ils sont listés dans `donnees/prenoms.txt`, un par ligne (`#`
commence un commentaire). On peut en ajouter ou en retirer à volonté : le fichier est relu à
chaque tirage, sans relancer. Le bouton 🎲 des boîtes « Ajouter aux favoris » et « Renommer », et
Fichier › Autre prénom au hasard (Ctrl+R), en tirent un autre.

**Nom du modèle** : jamais « sans titre ». Un nouveau modèle (Nouveau, préréglage) reçoit un
prénom tiré au hasard, repris dans le titre de la fenêtre, proposé à l'enregistrement
(`<prénom>.json`), aux exports et comme nom de favori. Un fichier ouvert garde son nom, un
favori chargé le sien. Pour sauvegarder ou partager ses favoris, il suffit de copier ce dossier. Le dossier est
surveillé : un favori copié ou effacé à la main apparaît ou disparaît dans l'onglet sans relancer.

**Maillages**

- *OBJ* : un objet par pièce (`verge`, `scrotum`), quadrangles, normales lissées, coordonnées UV
  (u = tour, v = axe).
- *STL* : binaire, triangulé.
- Unité au choix : centimètres, ou millimètres pour l'impression 3D.

**Images**, pour chaque vue choisie (`<préfixe>_<vue>…`) :

- `<préfixe>_<vue>.png` : rendu comme à l'écran, fond transparent possible ;
- `*_profondeur.png` (8 bits) et `*_profondeur_16bits.png` (16 bits) : blanc = proche ;
- `*_normales.png` : repère caméra (R = droite, V = haut, B = vers la caméra), fond (128, 128, 255) ;
- `*_masque.png` : silhouette blanche sur fond noir.

Pour une vue donnée, le rendu, la profondeur, les normales et le masque sont calculés avec la même
caméra. Ils se superposent au pixel près. Les vues standard cadrent automatiquement le modèle
affiché.

## Repère et unités

- Unités : centimètres.
- Axes : X latéral, Y vertical (vers le haut), Z vers l'avant.
- L'origine est au centre de la base de la verge, sur le plan pubien (z = 0).
- La règle de 10 cm est posée au sol dans le plan médian, à partir de z = 0.
- La règle de mesure part de la jonction pubis / verge, côté dorsal, et va vers la pointe du gland.
  Elle est dessinée juste au-dessus de la peau ; deux traits la relient au point de départ et à la
  pointe.

## Fonctionnement du code

### Du curseur à l'écran

```
 curseur ──valeurModifiee──▶ commande d'annulation (QUndoStack) ──▶ Parametres (valeurs bornées)
                                                                       │ copie
                                                                       ▼
                                     fil de travail : construire_modele(params)
                                       1. appliquer_erection   réglages apparents au taux d'érection
                                       2. construire_verge     axe + fonction rayon → grille balayée
                                       3. simuler_peau         plis de la peau sous l'érection complète
                                       4. construire_scrotum   sac simulé (en cache)
                                       5. construire_peau_unique  sac fondu dans la peau de la verge
                                       6. mesures (longueurs, circonférences, aires, volumes)
                                                                       │ Modele (pièces, axe, mesures)
                                                                       ▼
                    Scene.afficher : tampons VTK mis à jour en place (même topologie → aucun nouvel acteur),
                    couleurs de peau, extras (règles, objets, coupes), rendu
```

- **Les réglages sont des données.** `parametres.py` déclare chaque réglage une seule fois —
  valeur par défaut, bornes, pas, unité, libellé, aide, notation du schéma — avec `reglage(...)`
  dans une dataclass par groupe. Curseurs, recherche, fichiers JSON, annulation et tests de
  robustesse en sont tous déduits ; `interface/organisation.py` décide seulement dans quel onglet et
  quelle section chacun apparaît.
- **La géométrie est en NumPy/SciPy/Numba pur** : elle ignore tout de Qt et de VTK, s'utilise dans
  un script et se teste seule.
- **Un fil de travail** calcule le modèle pour que l'interface ne gèle jamais. Les demandes qui
  arrivent pendant un calcul sont fusionnées (seule la dernière est calculée) ; pendant le
  glissement d'un curseur, un aperçu à demi-résolution est utilisé si une reconstruction complète
  dépasse 25 ms. Les caches de la géométrie (scrotum, matrices creuses, noyaux Numba) ne servent
  donc jamais à deux calculs à la fois.
- **Affichage en place.** La topologie du maillage ne dépend que de la résolution : quand un réglage
  change, seules les positions des sommets sont recopiées dans les tampons VTK existants.
- **Jamais de plantage sur un réglage.** Toute exception de la géométrie est écrite dans
  `journal.log` ; le dernier modèle valide reste affiché et la barre d'état montre l'erreur.
- **Annulation.** Chaque changement passe par une `QUndoStack` : les petits mouvements d'un même
  curseur à moins de deux secondes d'intervalle fusionnent en une étape ; préréglages, fichiers et
  réinitialisations font une étape chacun.
- **Langues.** Les textes de l'interface sont écrits en français dans le code, dans `tr("…")`, et
  traduits par des tables (`traductions/en.py`, `traductions/reglages_en.py`). Les clés JSON restent
  en français : les fichiers sont les mêmes dans toutes les langues.

### Structure du projet

```
modeleur/
  i18n.py                langue de l'interface : tr(texte) traduit un texte source français
  traductions/           tables de traduction : en.py (interface), reglages_en.py (libellés et aides)
  parametres.py          paramètres : dataclasses par groupe, métadonnées (bornes, pas, unités,
                         libellés, aides), lecture/écriture bornée, (dé)sérialisation
  geometrie/             moteur géométrique, NumPy/SciPy pur, sans dépendance graphique
    fonctions.py         briques : transitions C∞, bosses angulaires, superellipses, max lissé
    axe.py               axe longitudinal, flexions θ_p et θ_d, repère à rotation minimale
    verge.py             profils, sections, gland, prépuce, socle, détails ; balayage → maillage
    pubis.py             face avant du socle : mont du pubis, périnée, cuisses, plis de l'aine
    scrotum.py           sac simulé : membrane, testicules, pesanteur, contacts (L-BFGS
                         préconditionné), subdivision de Catmull-Clark, rides ; forme analytique
    veines.py            réseau de veines ramifié (arbre aléatoire), relief et visibilité
    erection.py          érection partielle : pression, paroi à verrou, poutre sous pesanteur
                         et contact du scrotum, avancée de la peau
    peau_simulee.py      peau en particules et contraintes : glissement, pesanteur, plis
    anatomie.py          organes internes déduits de la surface : corps caverneux, albuginée,
                         spongieux, gland, urètre, fascia de Buck, racines, bulbe, vaisseaux
    maillage.py          structure Piece, topologie de grille, normales, mesures, bilan qualité
    modele.py            assemblage : construire_modele(Parametres) → Modele
  rendu/scene.py         moteur de rendu PyVista : acteurs mis à jour en place, matériaux,
                         éclairage, extras (isolignes, silhouette, règles…), image de référence
  rendu/peau.py          couleurs de peau procédurales, éclairage et textures de peau (GLSL injecté)
  rendu/zones.py         zones de couleur de la peau : masques, dégradés, emplacements
  rendu/objets.py        maillages et placement des objets de comparaison
  donnees.py             accès aux fichiers de données de donnees/
  comparaison.py         objets et repères de taille, rapports (sans Qt ni VTK)
  fichiers/              importation / exportation : JSON, OBJ, STL, PNG et cartes ; favoris
  interface/             interface PySide6 : fenêtre, panneaux générés depuis les métadonnées,
                         onglets des réglages (organisation.py), planches cotées (schemas.py),
                         onglet Couleurs (panneau_couleurs.py), onglets Favoris et Réglages
                         (panneau_reglages.py), thème et taille du
                         texte (apparence.py), dialogues, annulation
tests/                   tests géométriques, de performance et d'interface (pytest)
prereglages/             jeux de paramètres JSON
textures/etude_peau_02/  textures de peau : relief et rugosité par zone, couleur par carnation
donnees/                 données modifiables, hors du code :
  prenoms.txt            prénoms tirés au hasard (un par ligne)
  materiaux.json         préréglages de matériau (couleurs de peau, argile, plâtre…)
  zones_couleur.json     zones de couleur de la peau et emplacements (onglet Couleurs)
  textures_peau.json     bibliothèque de textures de peau, échelle et intensité du relief
  comparaison.json       objets de comparaison et repères de taille
```

### Utiliser le moteur dans un script

Le moteur géométrique ne connaît ni Qt ni VTK. On peut donc l'utiliser seul dans un script :

```python
from modeleur.parametres import Parametres
from modeleur.geometrie import construire_modele
from modeleur.fichiers.maillages import exporter_obj

p = Parametres()
p.axe.longueur_proximale = 5.5           # L_p
p.axe.flexion_distale = -15              # θ_d
p.epaisseurs.ventrale_intermediaire = 2.2   # h_v,i
m = construire_modele(p)
exporter_obj("modele.obj", m.pieces.values())
print(m.mesures)
```

### Étendre le programme

**Ajouter un paramètre.** Déclarer un champ avec `reglage(défaut, mini, maxi, pas, unité, libellé,
aide)` dans le groupe voulu de `parametres.py`, puis l'utiliser dans `geometrie/`. Le curseur, la
sauvegarde JSON, l'annulation et les tests de robustesse le prennent en compte automatiquement.
Ajouter aussi son libellé et son aide en anglais dans `traductions/reglages_en.py` (un test le vérifie).

**Ajouter un texte à l'interface.** L'écrire en français dans `tr("…")` (champs variables entre
accolades : `tr("Ouvrir {nom}", nom=…)`) et ajouter sa traduction dans `traductions/en.py`. Les
tests signalent tout texte passé à `tr()` sans traduction anglaise.

**Ajouter des données (sans code).** Les listes et préréglages vivent dans `donnees/`, pas dans le
code : prénoms (`prenoms.txt`), zones de couleur de la peau (`zones_couleur.json` : ordre,
emplacement et netteté par défaut, paramètres ; le `type` d'une zone choisit un des calculs de
`rendu/zones.py`), préréglages de matériau (`materiaux.json`, chaque entrée part
d'une `base`), objets de comparaison et repères de taille (`comparaison.json` ; la `forme` d'un
objet choisit un des maillages de `rendu/objets.py`). Les clés commençant par `_` sont des
commentaires. `tests/test_donnees.py` vérifie ces fichiers (champs connus, couleurs valides,
formes existantes). Un nouveau texte s'affiche en français tant qu'il n'a pas de traduction dans
`traductions/en.py`.

## Construction géométrique (les maths)

### Principe

La verge, le gland, le prépuce et le socle forment une seule surface balayée le long d'un axe
courbe. C'est une surface de révolution généralisée dont la section varie :

  X(a, φ) = C(a) + ρ(a, φ) · ( cos φ · N(a) + sin φ · B(a) )

- a est l'abscisse curviligne le long de l'axe longitudinal, en cm.
- φ est l'angle autour de l'axe : φ = 0 côté dorsal, φ = π côté ventral.
- C(a) est la courbe de l'axe ; (T, N, B) est son repère à rotation minimale.
- ρ(a, φ) est la fonction de rayon, qui porte toute l'anatomie.

Ce choix découple la posture (l'axe) de la morphologie (ρ). Les plans de référence du schéma sont
les plans normaux à l'axe : un plan est perpendiculaire à T, et sa coupe est le contour ρ(a, ·).

### Axe longitudinal et flexions (schéma A)

- La tangente est T(s) = (cos p · sin y, sin p, cos p · cos y), avec :
  - un tangage p(s) = α · ψ(s / s_α) + Φ(s) ;
  - un lacet y(s) = azimut · ψ(s / s_α) + Θ_l · G_l(s).
- α est l'élévation à la racine (planche G), atteinte sur la longueur de redressement s_α.
- Φ est la flexion sagittale du schéma : une interpolation monotone d'Hermite (PCHIP) des angles
  cumulés aux plans :
  - Φ(a_p) = 0 ;
  - Φ(a_p + L_p) = θ_p ;
  - Φ(a_p + L_p + L_i) = θ_p + θ_d ;
  - pente nulle aux plans proximal et pré-coronal.
- Conséquences :
  - l'angle entre deux plans successifs vaut exactement θ_p, puis θ_d ;
  - la courbure locale κ = Φ' est continue, nulle aux plans extrêmes, et répartie entre eux sans
    dépassement : les angles de flexion sont bien distincts de la courbure locale.
- G_l est la fonction de répartition d'une gaussienne fenêtrée. Θ_l est l'angle de courbure
  latérale.
- La courbe C(s) = ∫T est intégrée par trapèzes cumulés sur 4096 points, puis évaluée par
  interpolation de Hermite.
- Repère de Bishop (à rotation minimale), solution analytique : avec e_p = ∂T/∂p et
  e_y = ∂T/∂y / cos p, la normale vaut N = cos θ · e_p + sin θ · e_y, où θ' = y' · sin p. Les tests
  le comparent à la méthode de double réflexion (Wang et al., 2008) : écart inférieur à 0,05°.
- La torsion axiale ajoute une rotation τ(s) progressive des sections.

### Coupe transversale (schémas A, B et C)

- **Contour ovale exact.** Dans le plan de coupe, l'axe passe entre les deux corps caverneux. Le
  contour est une superellipse à demi-axes variables :

    |sin φ / a|ⁿ + |cos φ / b(φ)|ⁿ = ρ⁻ⁿ,  a = w / 2,  b(φ) = h_v + (h_d − h_v)(1 + cos φ)/2

  - On a donc ρ(0) = h_d, ρ(π) = h_v et ρ(±π/2) = w/2, exactement.
  - La dérivée de ρ·|sin φ| s'annule en ±π/2 : la plus grande largeur de la section vaut w, au
    niveau de l'axe, comme dans la vue du dessus.
  - L'exposant n(φ) passe en douceur de 2 (côté ventral) à 2 + 2 × aplatissement (côté dorsal).
    b et n sont C∞ en φ : le contour est C².
- **Entre les plans.** h_d, h_v et w suivent une interpolation cubique d'Hermite monotone par
  morceaux (PCHIP, C¹) par leurs valeurs aux trois plans : aucun dépassement entre les plans, et
  un extremum tombe exactement sur son plan (la largeur intermédiaire est la largeur au plan
  intermédiaire, pas un peu plus loin le long de l'axe). Au-delà, le prolongement est affine (C¹).
- **Corps spongieux.**
  - C'est le disque de centre (0, −δ_s) et de rayon R_s.
  - Près de la ligne médiane ventrale, le contour suit l'arc concentrique au corps spongieux qui
    passe par le point ventral : E(Δ) = δ_s cos Δ + √(r_E² − δ_s² sin² Δ), avec r_E = h_v − δ_s.
  - Le raccord se fait par un poids C∞ à support compact, de demi-largeur
    0,9 · arcsin(R_s / δ_s).
  - h_v reste exact. R_s règle l'étendue du relief et δ_s sa netteté.
  - Si h_v = δ_s + R_s, le corps spongieux est tangent au contour : c'est la relation du schéma.
    Si δ_s + R_s dépasse h_v, il fait saillie, l'épaisseur ventrale devient δ_s + R_s, et une
    remarque le signale.
- **Hors schéma.** Sillon dorsal entre les corps caverneux, et sillons latéro-ventraux de part et
  d'autre du corps spongieux.

### Gland (schéma A)

- **Construction.** Dans chaque plan méridien (a, ρ), le profil du gland est l'enveloppe
  extérieure de deux cercles de construction :
  - le cercle coronal, de rayon R_c, dont le sommet est à la saillie de la couronne au-dessus de
    la tige ;
  - la sphère apicale, de rayon R_a, centrée par défaut sur l'axe et tangente au plan de la pointe.
- **Profil.** Il se compose de l'arc coronal, du segment tangent commun, puis de l'arc apical, qui
  rejoint l'axe perpendiculairement à la pointe. La tangente extérieure commune est calculée en
  forme fermée : n · (c₂ − c₁) = R_c − R_a.
- **Creux dorsal du gland** règle en centimètres la profondeur de la concavité au milieu
  du raccord. Le creux s’atténue vers les flancs et rejoint les deux arcs en douceur.
- **Abaissement de la sphère apicale** déplace la pointe vers le côté ventral du modèle.
  Le déplacement part de zéro à la couronne et entraîne aussi le méat et le prépuce.
  Une valeur négative relève la pointe. Les deux réglages valent zéro par défaut.
- **Couronne.**
  - Elle est oblique, plus distale côté ventral, avec une encoche en V côté frein.
  - La saillie diminue vers le côté ventral.
  - Si la saillie dépasse R_c, une face postérieure en quart d'ellipse prolonge le cercle coronal
    jusqu'au fond du sillon.
- **Raccord.** La tige s'efface à partir du point où le cercle coronal en sort. La réunion
  tige-gland est un maximum lissé (C²), qui forme le sillon balano-préputial.
- **Méat.** C'est une fente creusée par déplacement le long de la normale.

### Prépuce, socle et détails

- **Prépuce.**
  - Enveloppe drapée : maximum glissant du rayon sous-jacent, lissé par un noyau gaussien, plus une
    épaisseur. Elle passe sur le sillon sans y plonger.
  - Le bord libre avance avec le paramètre de couverture (0 : rétracté, 1 : couvrant).
  - Débord distal, bout arrondi, plis et orifice plissé.
  - Recul du bourrelet rétracté : en érection, le feuillet interne se déplie sur la tige et le
    bourrelet du prépuce se retrouve 2 à 4 cm sous la couronne. La peau entre les deux est un
    peu plus rosée (vers la teinte du gland). Sans effet quand le gland est couvert.
- **Socle pubien.**
  - Plaque en superellipse bombée.
  - La jonction avec la tige est un congé G2 (quart de superellipse d'exposant 3) de rayon
    réglable. Le plan proximal est placé à la fin de ce congé.
  - La face avant est un vrai pubis (`geometrie/pubis.py`), champ de hauteur z = −h(x, y)
    partagé par la verge, la simulation du scrotum et la peau unique :
    h = H_m·(1 − ψ(w)) (mont du pubis, qui recule vers le bord) + g(ρ)·[p·s(t)·c(x) + pli de l'aine].
    Le périnée recule de p sous la racine (s(t) = t²(2 − t), t = descente vers le bas du socle),
    seulement entre les cuisses (c(x) = exp(−(x/e)⁴), e = demi-écart des cuisses) ; les cuisses
    restent en avant et encadrent le scrotum. g(ρ) garde la paroi plane là où le congé la
    rejoint, et un rayon saturé donne une pente radiale nulle au bord arrondi.
  - Le scrotum pend sous la racine, adossé à cette paroi (son centre suit le périnée qui
    recule), au lieu d'être posé devant une plaque plate.
- **Détails.**
  - Raphé ventral.
  - Veines : réseau ramifié, voir plus bas.

Toutes les transitions entre régions utilisent la fonction C∞

  ψ(x) = f(x) / (f(x) + f(1 − x)),  f(x) = exp(−1/x) pour x > 0, sinon 0.

Elle a toutes ses dérivées nulles aux bords, ce qui évite toute arête ou cassure de reflet. Les
réunions de formes utilisent un maximum lissé (Quilez).

### Échantillonnage et maillage

- Chaque méridien est d'abord évalué finement (700 à 3000 points). Il est ensuite rééchantillonné
  selon une abscisse curviligne pondérée : poids par région et angle tourné de la courbe méridienne.
  Les sections se concentrent ainsi sur la couronne, le sillon, le bord du prépuce et le congé, et
  s'espacent sur la tige.
- Le maillage est une grille (sections × méridiens) fermée par deux pôles : il est étanche, orienté
  (normales sortantes) et sans arête non manifold.
- Sa topologie ne dépend que de la résolution. Quand un paramètre change, seules les positions sont
  remplacées dans les tampons VTK, sans recréer les acteurs.
- Les normales sont lissées par sommet : somme des normales de faces pondérées par l'aire, via une
  matrice d'incidence creuse mise en cache.

### Veines

Anatomie visée : seules les veines superficielles se voient sous la peau. La veine dorsale
superficielle suit la ligne médiane du dos sur presque toute la tige. Elle naît près du gland de
la réunion de deux veines dorsolatérales, reçoit des affluents qui contournent la tige, et
s'incline d'un côté à la racine pour se jeter dans les veines pudendales externes (le plus souvent
à gauche). La veine dorsale profonde et les artères dorsales sont sous le fascia de Buck : invisibles.
« L'aller et le retour » existe donc bien, mais seul le retour veineux superficiel est visible.

Le réseau est un arbre aléatoire, reproductible par graine, construit dans le plan déroulé
(a, φ · ρ̄) :

1. Racines à la base : la veine dorsale (inclinée à gauche du sujet trois fois sur quatre, elle
   rejoint la ligne médiane en 1 à 2 cm) et 0 à 4 troncs latéraux. La veine dorsale ne se divise
   en deux veines dorsolatérales qu'entre 62 et 86 % de la longueur. Variante « veine dorsale
   dédoublée » : division entre 8 et 40 %, deux veines dorsolatérales le long du dos.
2. Chaque vaisseau avance par pas de 0,4 mm. Sa direction β suit une marche aléatoire
   d'Ornstein-Uhlenbeck : rappel vers une direction cible plus un bruit gaussien (la sinuosité).
   Les veines dorsales sont rappelées vers leur bande dorsolatérale.
3. À chaque pas, le vaisseau se divise avec une probabilité λ / (1 + 0,6 g), g étant la
   génération : plus on avance, plus il y a de divisions, et les petites branches se divisent moins.
   La fille part en oblique d'un côté ou de l'autre ; les calibres suivent la loi de Murray
   r³ = r₁³ + r₂³.
4. Un vaisseau s'arrête au sillon coronal, quand il devient trop fin, quand il rejoint la ligne
   médiane ventrale (corps spongieux), ou quand il touche une autre veine (anastomose, détectée par
   hachage spatial). Les bouts libres s'effilent.

Relief et teinte : chaque sommet reçoit une bosse compacte h (1 − u²)³ (u = distance / largeur),
d'autant plus large et basse que la veine est profonde. La même distance donne une visibilité, plus
large que le vaisseau (diffusion dans la peau) et proportionnelle à son calibre : la couleur tire vers
un bleu-violet sombre sur les grosses veines, les petites se voient surtout par leur relief.

### Scrotum

Le sac est simulé : deux testicules (ellipsoïdes rigides) dans une membrane de peau, à l'équilibre
statique sous la pesanteur. On minimise l'énergie

  E = étirement + flexion + pesanteur + volume + contacts + cordons

- **Étirement** : ressorts sur les arêtes, avec un modèle de membrane à champ de tension (rigidité
  divisée par 25 en compression : la peau plisse au lieu de résister).
- **Flexion** : écart du laplacien à celui de la forme au repos. Le raphé a une courbure de repos
  creusée.
- **Pesanteur** sur la peau et les testicules, plus une pénalité de volume (plénitude).
- **Contacts** pénalisés : peau / testicules gonflés de l'épaisseur du tissu, peau / paroi
  pubienne, peau / verge vue comme une chaîne de sphères. Le septum garde chaque testicule dans sa
  moitié ; les cordons spermatiques limitent leur descente.
- **Résolution** : L-BFGS préconditionné (laplacien du graphe + diagonale des contacts, factorisé
  une fois), recherche linéaire d'Armijo, sur une sphère cubique grossière (≤ 16 × 16 par face).
  Le résultat est subdivisé (Catmull-Clark, matrice creuse en cache), puis reçoit les rides
  (déplacement normal pondéré par la compression) et le raphé.
- Environ 80 itérations, 75 ms. Le résultat est mis en cache : changer un réglage de la verge sans
  effet sur le sac ne relance pas le calcul. Pendant le glissement d'un curseur, la simulation
  repart de l'état précédent.
- Réglages : relâchement (pesanteur), contraction (froid : peau plus raide, rides, sac remonté),
  plénitude, épaisseur du tissu, écartement et asymétrie des testicules, col, abaissement, avancée.
- Peau unique décochée, c'est une pièce fermée distincte de la verge. Cochée, le sac simulé sert
  de forme de départ à la poche de la peau unique (ci-dessous).

### Peau unique (verge et scrotum)

La peau du scrotum est la même nappe que celle de la verge (module `peau_unique.py`) :

- **Couture** : un rectangle de la grille de la verge, côté ventral, est retiré. Il va de la paroi
  sous la racine (jusqu'où le sac s'y adosse, comme le périnée) au dessous de la tige
  (« attache sous la verge »), sur toute la moitié ventrale de la base (55° à 100° de part et
  d'autre du méridien ventral, selon la largeur du sac). L'orientation de la poche est déduite
  des faces de verge qui bordent la couture. Son bord est la boucle de couture.
- **Poche** : des anneaux partent de cette boucle et descendent jusqu'à un pôle sous le sac, en
  grille sphérique régulière (les sommets serrés aux coins de la couture se répartissent en
  descendant). Chaque méridien part de la couture par une courbe de Hermite tangente à la peau
  de la verge, puis suit le sac simulé là où il sort de la verge (le sac simulé était posé contre
  la base et y débordait). Les anneaux sont à fraction égale de la longueur de chaque méridien.
- **Tissu** : la poche et une bande de 1,2 cm de verge autour de la couture sont une membrane à
  l'équilibre statique : étirement (raide en traction, souple en compression), flexion (sans
  courbure de repos près de la couture : la jonction devient un congé lisse), pesanteur,
  adhérence au sac simulé (seulement à plus de 2 cm de la couture), pression du tissu qui remplit
  le sac (réglage « Plénitude » : le haut du sac reste plein sous la verge, sans col pincé),
  contacts avec les testicules, la verge et la paroi, réévalués tous les 100 tours ; le dos du
  sac plaqué contre la paroi s'y étale à plat. Une passe finale sort de la verge tout sommet de
  la poche qui y serait resté.
  Résolution par Gauss-Seidel par sommet, compilée avec **Numba** (environ 0,2 s, 400 tours ;
  60 tours en aperçu, depuis l'équilibre précédent).
- **Matériau continu** : l'attribut `poids_scrotum` passe de 0 à 1 sur environ 2,6 cm de part et
  d'autre de la couture ; teinte, micro-relief et reflets se mélangent. Rides du dartos et raphé
  sur la poche.
- Les sommets de la verge gardent leurs indices ; la poche est ajoutée après eux.

### Longueur mesurée

« Longueur à la règle (pubis → pointe) » : ce qu'une personne lirait avec une règle droite posée
sur le dos de la verge, sans appuyer (protocole clinique NBPEL). Le zéro est à la jonction peau du
pubis / verge côté dorsal ; on lit la graduation en face de la pointe du gland. Sur une verge courbée
c'est la corde, plus courte que la longueur de l'axe ou la longueur le long de la peau.

« Longueur os pressé » : la même plus le coussinet graisseux pubien, écrasé quand on enfonce la
règle jusqu'à l'os (protocole BPEL, le plus utilisé dans les études).

### Rendu de la peau

- **Zones de couleur** (`rendu/zones.py`) : chaque zone donne à chaque sommet une distance
  signée d (cm, > 0 dedans) à son bord, tirée des attributs du maillage (position axiale,
  distance au pied du sillon de son méridien, arc depuis le méridien ventral, poids du gland et
  du scrotum, profondeur des plis, régions). Son masque vaut m = s(½ + d / l), s(t) = 3t² − 2t³,
  avec une largeur de dégradé l = l_min + (l_max − l_min)(1 − netteté)², de 3 cm (0 %) à 0,2 mm
  (100 %). Les zones sont peintes de bas en haut : c ← (1 − m) c + m · couleur de leur emplacement.
- **Couleurs par sommet** : par-dessus les zones, tige un peu plus pigmentée, couronne et sillon
  plus soutenus, méat plus rouge. Trois octaves de bruit 3D
  donnent des variations de pigmentation et de rougeur. Les veines teintent la peau. Les zones
  (couronne, sillon, méat) sont adoucies sur les sommets voisins, sans marches de la grille.
- **Creux et plis assombris** (réglage « Creux et plis assombris ») : courbure concave mesurée
  sur le maillage à deux échelles (fine : plis et rides ; large : sillon, pied de la couronne,
  jonctions), qui assombrit et rougit la teinte.
- **Éclairage** (GLSL injecté après celui de VTK) :
  - diffusion sous-cutanée approchée par un éclairage enveloppant dont l'enveloppe dépend de la
    couleur (le rouge pénètre plus loin dans l'ombre) ;
  - spéculaire de Blinn-Phong normalisé à deux lobes, pondéré par Fresnel (Schlick, F₀ = 0,028) ;
  - transmission à contre-jour sur les bords minces, et léger velouté rasant (absent des
    muqueuses) ;
  - muqueuses humides (gland, méat, feuillet interne ; réglage « Muqueuses : reflet humide ») :
    reflet plus net et plus fort, F₀ = 0,04 ;
  - micro-relief procédural (pores épars, lignes de flexion douces, grain, ondulations) en coordonnées du
    modèle, appliqué par perturbation de la normale (Mikkelsen) ; chaque octave s'efface sous la
    taille d'un pixel.
- Actif en mode Surface, couleurs « Matériau », hors PBR. Les préréglages Argile, Plâtre et Gris
  le désactivent.

### Anatomie interne

Document de référence : [docs/anatomie_physique.md](docs/anatomie_physique.md) (composants,
propriétés, liaisons, érection, sources). Les paramètres visibles décrivent l'état érigé ; les
organes sont placés à l'intérieur, section par section, le long du même axe :

- **Peau + dartos, puis fascia de Buck.** On les retire du contour. Ce qui reste contient les
  trois corps érectiles et les vaisseaux dorsaux.
- **Corps spongieux.** Disque (δ_s, R_s) du schéma C, moins les enveloppes. Il s'élargit en bulbe
  derrière la paroi pubienne et se prolonge dans le gland.
- **Corps caverneux.**
  - Deux superellipses remplissent la partie dorsale, de part et d'autre de la cloison.
  - Elles sont repoussées hors du spongieux et des vaisseaux.
  - L'albuginée est leur paroi : épaisse en dorsal, fine en ventral. La cloison médiane est de
    l'albuginée commune aux deux corps.
  - Leurs pointes mousses s'enfoncent sous le gland.
  - Derrière le pubis, les racines reculent en quart de cercle, dans l'épaisseur du socle, puis
    descendent en s'écartant.
- **Urètre.** Fente transversale dans la tige, verticale au méat.
- **Vaisseaux.** Veine dorsale profonde, artères dorsales et artères caverneuses.

Affichage (onglet Affichage, ou boutons Anatomie et Coupe) :
- **Sans coupe**, la peau devient translucide.
- **Avec une coupe**, les faces coupées sont pleines : clip_closed_surface, avec un léger décalage
  par organe pour que les plus profonds passent devant.
- La coupe sagittale peut être décalée latéralement, par exemple −0,6 cm pour traverser le corps
  caverneux droit. La coupe transversale se place de 0 % (pubis) à 100 % (pointe).
- Les organes sont calculés à la première demande (≈ 90 ms), puis gardés avec le modèle.

### Érection (physique)

Le groupe « Érection (physique) » est en tête du panneau. Tous les autres paramètres décrivent
l'état à 100 % ; le curseur **Taux** (0–120 %) en déduit l'état partiel, sans toucher aux
réglages enregistrés (le modèle à 100 % est exactement celui des paramètres).

- **Pression.** P = 8 + 92·taux^2,2 mmHg dans les corps caverneux (100 mmHg à 100 %, 250 mmHg à
  120 %, phase rigide) ; 40 % de cette pression dans le spongieux et le gland.
- **Paroi.** L'albuginée est souple puis se bloque : l'étirement monte vite jusqu'à ~35 mmHg
  (sections) et ~45 mmHg (longueurs), puis ne bouge presque plus. Les rapports flasque/érigé se
  règlent : longueur 0,70, circonférence 0,80, gland 0,85. Au repos la paroi s'épaissit et les
  veines s'effacent.
- **Port.** La tige est une poutre discrète (48 segments) dont la raideur va de 8 kPa (flasque) à
  3 MPa (rigide), retenue par le ligament suspenseur et les racines, sous son poids et au contact
  du scrotum (pénalité sur une ellipse), résolue par L-BFGS avec gradient exact. Sa forme au
  repos est choisie pour qu'à 100 % elle tienne exactement la posture et les flexions réglées.
  Les courbures latérales et l'azimut s'effacent avec le verrouillage. **Tonus** (−1..1) : +1 =
  repos rétracté (froid, tige et gland plus petits), −1 = repos relâché (chaleur).
- **Peau.** Sa longueur est conservée : quand la tige raccourcit, le prépuce rétracté avance puis
  recouvre le gland ; une fois le gland couvert, le surplus allonge le bout en cône, et un
  prépuce qui a dépassé le plus large du gland se referme sur la pointe.
- Mesures ajoutées : pression intracaverneuse et rigidité relative.
- **Contacts verge / scrotum.** Pendant la simulation, la peau du sac reste hors d'une chaîne de
  sphères englobant chaque section de la verge (centrées du côté le plus épais). Ensuite, une passe
  finale compare chaque sommet du sac à la surface réelle de la verge (distance signée au point le
  plus proche) et repousse la peau, avec un creux étalé sur les voisins, jusqu'à ce que plus rien
  ne traverse (≈ 25 ms). Seule l'attache, sur les 8 premiers millimètres contre la paroi pubienne,
  reste soudée.
- Limites : la « longueur à la règle » n'a pas de sens pour une verge pendante ; la peau ne fait
  pas encore de plis (étape 4) ; la verge évite une ellipse qui approche le sac, pas sa forme
  simulée.

### Peau simulée (étape 4)

[modeleur/geometrie/peau_simulee.py](modeleur/geometrie/peau_simulee.py). Sous 100 %, la peau de
la tige et du prépuce devient une membrane de particules et de contraintes (dynamique par
positions, Jacobi vectorisé sur la grille du maillage) :

- étirement raide en traction, presque libre en compression (elle plisse au lieu de pousser) ;
  flexion par arêtes à un sommet d'écart ;
- adhérence au corps (tissu aréolaire du dartos), forte là où la peau repose, faible là où le
  prépuce ne repose sur rien ; pesanteur proportionnelle au relâchement ;
- contact avec le corps sous-jacent et la calotte du gland ; racine et gland découvert fixes ;
- longueurs de repos : la peau garde sa surface d'érection, moins sa propre rétraction élastique
  (≈ 18 %) ; le surplus restant, mesuré arête par arête, devient des plis de hauteur
  A = (λ/π)·√ε (hauteur qui conserve la longueur de peau), longitudinaux ou en anneaux.

Réglages (groupe Érection) : **Peau : souplesse** et **Peau : plis au repos**. Un calcul complet
prend ≈ 0,5 s ; pendant le glissement d'un curseur, l'aperçu part de l'équilibre précédent avec
12 itérations (≈ 0,13 s). À partir du verrouillage de la paroi (≈ 75 %), la peau n'est plus
simulée et le modèle est exactement celui des paramètres.

Prépuce : **Pans du frein** (0–1,5) règle l'avancée de la languette du frein sur le gland quand
le prépuce est rétracté. Les pans convergent toujours en V vers le frein, sur 1,2 cm au plus
(0 = pas de V).

## Tests, performances et stabilité

```powershell
.venv\Scripts\python.exe -m pytest tests            # 249 tests, environ 16 min
.venv\Scripts\python.exe -m pytest tests\test_performance.py -s   # tableau des temps
```

Sous macOS / Linux : `.venv/bin/python -m pytest tests`.

Les tests vérifient :

- les fonctions de base, le repère de Bishop contre la double réflexion et la longueur de l'axe ;
- les angles de flexion θ_p et θ_d entre plans (exacts, sans dépassement, courbure nulle aux plans
  extrêmes) ;
- l'étanchéité, l'orientation et l'absence de triangles dégénérés ;
- les cotes du schéma mesurées sur le maillage : h_d, h_v et w dans les trois plans, pour des
  valeurs tirées au hasard (écart inférieur à 0,3 %) ;
- la relation h_v = δ_s + R_s quand le corps spongieux fait saillie ;
- le gland tangent au cercle coronal R_c et à la sphère apicale R_a ;
- la conversion des fichiers des formats 1 et 2 ;
- la convergence du lissage avec la résolution ;
- la topologie constante ;
- 60 tirages aléatoires de tous les paramètres, et tous les paramètres à leur minimum puis à leur
  maximum ;
- la lecture des préréglages et le bornage JSON ;
- le scrotum simulé : testicules à l'intérieur du sac, de part et d'autre du septum, déterminisme,
  cache, effet de la pesanteur et de la contraction, options ;
- le réseau de veines : déterminisme par graine, arbre enraciné à la base, calibres décroissants,
  loi de Murray à chaque division, une seule bifurcation dorsale, veine dorsale sur la ligne
  médiane et divisée près du gland (près de la base en variante dédoublée) ;
- la longueur à la règle (comprise entre 85 % de l'axe et la longueur dorsale, plus courte sur une
  verge courbée) et la longueur os pressé ;
- les couleurs de peau et la compilation du shader de peau pour chaque éclairage ;
- l'anatomie interne : organes fermés et orientés, contenus dans la peau, emboîtés (caverneux
  dans l'albuginée, urètre dans le spongieux), robustes aux préréglages et aux réglages
  extrêmes ; affichage translucide, coupes sagittale et transversale ;
- l'érection : identité et continuité à 100 %, loi de paroi, rapports de taille au repos,
  monotonie, avancée de la peau, peau simulée (inchangée à 100 %, déterministe, hors du corps), préréglages et réglages extrêmes à 0 et 50 % ; verge et scrotum
  qui ne se traversent pas à 0, 40 et 100 % ;
- les favoris : nom tiré au hasard, enregistrement, liste, renommage, mise à jour, suppression, fichiers illisibles ;
- la langue : anglais par défaut, français sur demande, chaque réglage et chaque texte de
  l'interface traduit (mêmes champs variables), aucun texte demandé sans traduction pendant les
  essais de l'interface ;
- l'interface : rafales de modifications, annuler / rétablir, tous les modes d'affichage, aperçu
  au glissement, fichiers et exports, endurance mémoire, barre des vues, onglet Favoris
  (ajout, chargement annulable, filtre, renommage, mise à jour, suppression), onglet Réglages
  (thème et taille du texte en direct, langue au redémarrage, cases reliées au menu, disposition), objet de comparaison (acteurs de la scène, rapports, menu de la
  barre, état enregistré) ; rapports de comparaison, maillages et placement des objets.

Temps mesurés (Ryzen 9 5900X) :

| Résolution (méridiens × sections) | Sommets | Construction |
|---|---|---|
| 64 × 130 (aperçu) | 10 596 | 28 ms |
| 96 × 200 | 25 156 | 53 ms |
| 128 × 260 (défaut) | 42 628 | 86 ms |
| 192 × 400 | 100 996 | 196 ms |
| 256 × 520 | 187 908 | 326 ms |

Ces temps comprennent la verge avec ses veines ; le scrotum vient du cache. Une nouvelle
simulation du sac ajoute environ 75 ms.

- Dans l'interface, une modification de la verge prend environ 90 à 130 ms, affichage compris ;
  une modification du scrotum, environ 75 ms de plus.
- Mémoire stable : le moteur seul reste à 83–84 Mo sur 1 200 reconstructions, et l'interface ne
  grossit pas sur 300 modifications.

## Limites connues

- **Pôles.**
  - Les deux extrémités de la grille, au méat et à l'arrière du socle, sont fermées en éventail de
    triangles.
  - Cela n'a pas d'effet visible en ombrage lisse. En vue filaire, on voit une étoile de méridiens au
    méat.
- **Pièces séparées.**
  - Scrotum et verge sont deux maillages fermés distincts, qui peuvent se chevaucher, surtout au
    repos.
  - Pour une impression 3D d'un seul tenant, faire une union booléenne dans un outil de maillage
    (Blender, par exemple). La plupart des trancheurs acceptent aussi des coques qui se chevauchent.
- **Auto-intersection.**
  - Des courbures extrêmes combinées à de grandes circonférences peuvent faire se croiser la
    surface côté concave.
  - La barre d'état le signale dès que κ · ρmax dépasse 0,97.
- **Ombres.**
  - Les ombres portées VTK sont désactivées : elles sont instables dans le contexte OpenGL de Qt.
  - L'occlusion ambiante (SSAO) assure le relief.
- **Lignes de sections sur le socle.**
  - Elles suivent la paramétrisation de chaque méridien et paraissent donc ondulées.
  - C'est uniquement un effet d'affichage.
- **Rendu.**
  - La peau est approchée : pas de vraie diffusion volumique ni de texture photographique. Les
    poils ne sont pas modélisés.
  - Le shader de peau demande au moins deux lumières directionnelles ; sinon VTK garde son
    éclairage.
  - Le matériau PBR est plus sombre que le Phong par défaut : augmenter l'intensité de l'éclairage.
- **Scrotum simulé.**
  - Équilibre statique seulement : pas de dynamique (balancement).
  - Le contact avec la verge passe par une chaîne de sphères : un léger chevauchement reste
    possible avec des formes très éloignées d'un cylindre.

## Dépannage

| Symptôme | Que faire |
|---|---|
| Vue 3D noire, ou le programme se ferme au démarrage sur une erreur OpenGL | Mettre à jour le pilote graphique. Dans une machine virtuelle ou une session à distance, activer l'accélération 3D ou lancer le programme en local. Sur un portable à deux puces graphiques, choisir la carte dédiée pour Python. |
| Linux : `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"` | Installer les bibliothèques du système listées dans [Installation](#installation). Sous Wayland, `QT_QPA_PLATFORM=xcb` peut aider. |
| Premier lancement lent | Normal : Numba compile une fois le solveur de la peau (cache dans `modeleur/geometrie/__pycache__`). |
| Interface trop petite ou trop grande | **Réglages → Échelle de l'interface** (100–200 %) et **Taille du texte**. |
| Lent sur un ordinateur modeste | Garder *Réglages › Aperçu allégé pendant le glissement* coché, et baisser la résolution dans *Interne › Résolution du maillage*. |
| Autre chose | Le journal `journal.log`, à côté du programme, contient le détail de l'erreur : le joindre pour signaler un problème. |

## Licence

[MIT](LICENSE) © 2026 HeureBleue. Vous pouvez utiliser, copier, modifier et redistribuer le code, y
compris dans un travail commercial, à condition de conserver la mention de copyright et le texte de
la licence. Aucune garantie.
