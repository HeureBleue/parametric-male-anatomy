# Modèle anatomique et physique — étape 1 : les composants

> **État.**
> - Étape 1 (ce document) : faite.
> - Étape 2 (géométrie interne tirée des paramètres, vue en coupe) : faite. Voir
>   `modeleur/geometrie/anatomie.py`, le groupe de paramètres « Anatomie interne » et les boutons
>   Anatomie et Coupe.
> - Étape 3 (érection partielle) : faite. Voir `modeleur/geometrie/erection.py` et le groupe
>   « Érection (physique) ». Constantes : P = 8 + 92·taux^2,2 mmHg, verrous 35/45 mmHg,
>   E = 8 kPa → 3 MPa, ρ = 1050 kg/m³, spongieux à 0,4·P.
> - Étape 4 (peau simulée) : faite. Voir `modeleur/geometrie/peau_simulee.py` : membrane en
>   dynamique par positions (champ de tension), adhérence au corps, pesanteur, contact, plis
>   de hauteur (λ/π)·√ε tirés de la compression restante ; rétraction élastique de la peau ≈ 18 %.
> - Étape 5 (rendu) : faite. Muqueuses humides (reflet plus net, F₀ = 0,04), creux et plis
>   assombris par la courbure concave à deux échelles, teintes de zones adoucies ; voir
>   `modeleur/rendu/peau.py`.

Document de travail pour passer d'un modèle « de surface » à un modèle anatomique. Il recense les
composants du pénis, leurs propriétés mécaniques connues, la façon dont ils sont reliés et leur
réaction à l'érection, puis indique comment on les tire des paramètres actuels.

Convention : les chiffres sourcés renvoient à la liste en fin de document. Ce qui n'est pas
sourcé est marqué **(hypothèse)** et deviendra un réglage, pas une constante cachée.

---

## 0. Principe directeur

- **Les paramètres actuels décrivent l'état érigé à 100 %.** Ils ne changent pas. À 100 %, le
  nouveau modèle doit redonner exactement la surface actuelle.
- **On résout un problème inverse.** Pour chaque section le long de l'axe, on place à l'intérieur de
  la surface actuelle les enveloppes (peau, dartos, fascia de Buck) puis les trois corps érectiles.
  Leur forme érigée devient la **forme « verrouillée »** de l'albuginée : la taille qu'elle ne peut
  plus dépasser.
- **L'érection partielle se calcule ensuite**, en baissant la pression dans les corps caverneux.
- **Ce qui n'est pas déterminé par la forme érigée devient un paramètre.** La forme érigée ne dit
  rien de la taille au repos : deux pénis identiques en érection peuvent être très différents au
  repos (« growers » et « showers »). Il faut donc un ou deux paramètres de plus (§ 5).

---

## 1. Les composants

### 1.1 Corps caverneux (×2) — la structure porteuse

- **Forme.** Deux cylindres côte à côte, dans la partie dorsale de la tige.
  - Ils sont fusionnés sur la ligne médiane par une cloison (septum).
  - La section commune ressemble à un « 8 » aplati, avec une gouttière dorsale (vaisseaux) et une
    gouttière ventrale où loge le corps spongieux [2, 3].
  - Ils ne sont pas cylindriques le long de l'axe.
- **Les trois zones le long de l'axe :**

  | Zone | Où | Forme |
  |---|---|---|
  | Racines (crura) | Sous l'arcade pubienne, attachées de chaque côté aux branches ischio-pubiennes [3] | Fines et divergentes |
  | Corps | Dans la tige | Les deux corps se rejoignent |
  | Extrémités | Sous le gland, dans sa concavité | Pointes mousses [3] |

- **Longueur cachée.** La partie fixe, sous le pubis, est à peu près aussi longue que la partie
  visible [1].
- **Contenu.** Le tissu caverneux : des espaces sanguins (sinusoïdes) séparés de travées de muscle
  lisse. Au repos le muscle est contracté et les sinusoïdes sont presque vides. En érection, il se
  relâche et ils se remplissent [1, 4].
- **Artères caverneuses.** Une par corps, à peu près centrale, d'environ 1 mm [1, 3].
- **Mécanique.** Le tissu caverneux lui-même est mou. C'est le sang sous pression, contenu par
  l'albuginée, qui donne la rigidité, comme un pneu [1].

### 1.2 Albuginée — l'enveloppe des corps caverneux

C'est le tissu le plus important du modèle : c'est lui qui fixe la taille et la rigidité en érection.

- **Structure en deux couches [1, 5, 6] :**
  - une couche interne de faisceaux **circulaires**, qui contient le tissu caverneux ;
  - une couche externe de faisceaux **longitudinaux**, qui va du gland jusqu'aux racines.
- **Constituants.** Du collagène ondulé au repos, qui se redresse en érection, et environ 5 % de
  fibres élastiques [1, 7].
  - **Ondulation et loi « à verrou ».** Le collagène plié se déplie d'abord sans résistance, puis se
    tend. La raideur monte alors brutalement : c'est une loi très non linéaire [7].
- **Une épaisseur qui dépend de la position autour de la section.** Mesures sur cadavres [5] :

  | Position | Épaisseur |
  |---|---|
  | 7 h | 0,8 mm |
  | 9 h | 1,2 mm |
  | 11 h | 2,2 mm |

  - Le **côté ventral**, entre 5 h et 7 h, sous le corps spongieux, **n'a pas de couche
    longitudinale**. C'est la zone la plus fine et la plus faible [5].
  - D'autres sources donnent 1,5 à 3 mm sans préciser l'état [8].
  - L'albuginée s'amincit en érection. Le chiffre souvent cité de 2 → 0,5 mm n'a pas pu être
    rattaché à une étude primaire **(à confirmer)**.
- **Raideur : fortement anisotrope et très dispersée.**

  | Mesure | Valeur |
  |---|---|
  | Module de Young (revue de toutes les études) | 5 à 118 MPa [9] |
  | Résistance à la rupture (revue) | 1,1 à 6,1 MPa [9] |
  | Tissu humain frais, sens longitudinal | ≈ 8 MPa [10] |
  | Tissu humain frais, sens circulaire | ≈ 10 MPa [10] |
  | Valeur souvent reprise | ≈ 12 MPa [11, 12] |
  | Porc, sens longitudinal | ≈ 60 MPa [10] |
  | Porc, sens circulaire | ≈ 8 MPa [10] |

- **Ordre de grandeur de la tension en érection.** Avec P = 100 mmHg (13,3 kPa), un rayon
  r ≈ 0,8 cm et une épaisseur t ≈ 1 mm, la contrainte circulaire vaut σ = P·r/t ≈ 0,1 MPa. Elle
  reste loin de la rupture. La rupture (fracture du pénis) demande un choc en flexion, pas la seule
  pression.
- **Ce qu'en fait le modèle.** Ni la valeur exacte du module, ni l'épaisseur exacte ne comptent
  vraiment. Ce qui compte :
  1. la **taille de verrouillage**, donnée par les paramètres actuels ;
  2. la **forme de la loi** : très souple puis bloquée ;
  3. l'**asymétrie** : le ventral est plus fin et n'a pas de fibres longitudinales.

  L'asymétrie de longueur verrouillée entre le dos et le ventre est **l'origine naturelle des
  courbures** (paramètres θ_p, θ_d).

### 1.3 Cloison (septum) intercaverneuse

- Elle vient de l'albuginée et sépare les deux corps sur la ligne médiane [3].
- Elle est **incomplète**, surtout vers l'avant (en peigne). Les deux corps communiquent et ont donc
  **la même pression** : on les traite comme un seul compartiment hydraulique [13].
- **Rôle mécanique.** Elle relie les deux corps en flexion : ils plient ensemble comme une seule
  poutre.

### 1.4 Corps spongieux, bulbe et gland

- **Forme le long de l'axe :**

  | Zone | Où | Forme |
  |---|---|---|
  | Bulbe | En arrière, sous le pubis | Renflé ; entouré par le muscle bulbospongieux |
  | Tige | Dans la gouttière ventrale des corps caverneux | Fin |
  | Gland | À l'avant | S'élargit et coiffe les pointes des corps caverneux [3] |

- **Enveloppe fine**, sans l'organisation en deux couches. Le spongieux gonfle mais **ne devient
  pas rigide** [1].
- **Pression.** Environ ⅓ à ½ de celle des corps caverneux en érection [14]. Elle n'augmente
  vraiment que pendant les contractions musculaires (phase rigide, éjaculation) [14].
  - C'est pour cela que le gland reste mou et que l'urètre reste ouvert [1].
- **Dans les paramètres actuels :**
  - δ_s (décalage) et R_s (rayon) décrivent déjà sa position et sa taille dans la tige ;
  - le groupe « Gland » décrit sa partie distale.

### 1.5 Urètre

- C'est un canal **collabé** au repos : sa lumière est virtuelle (une fente) [3].
- Il court dans le corps spongieux, à peu près en son centre dans la tige, et s'ouvre au méat.
- **Mécanique :** négligeable. C'est une cavité qui suit le spongieux.

### 1.6 Fascia de Buck

- Une gaine dense de fibres longitudinales qui entoure ensemble les trois corps érectiles [15, 16].
- Elle est **solidement attachée à l'albuginée**, sans glissement [16].
- Elle crée un compartiment dorsal qui contient [16] :
  - la veine dorsale profonde, sur la ligne médiane ;
  - les deux artères dorsales ;
  - les nerfs dorsaux.
- **Pour le modèle :** une couche mince (quelques dixièmes de mm **(hypothèse)**), solidaire des
  corps. C'est la surface sur laquelle la peau glisse.

### 1.7 Dartos et peau

- **Le dartos est la couche de glissement.**
  - Il est fait de tissu conjonctif lâche et d'un peu de muscle lisse, sans graisse.
  - Il est **lâchement attaché au fascia de Buck**, ce qui permet à la peau de glisser librement
    sur la tige [15, 17].
  - Il a deux sous-couches : une superficielle épaisse et lâche, une profonde fine et dense
    posée sur le Buck [17].
- **Veines visibles.** Les veines superficielles du dos, celles qu'on voit sous la peau, courent dans
  le dartos [3]. La veine dorsale profonde, elle, est sous le Buck et ne se voit normalement pas.
- **La peau** est fine et très mobile sur la tige.
  - Elle est **fixée fermement au niveau du gland**, au sillon coronal [18].
  - Elle est en excès au repos (plis) et tendue en érection.
- **Le prépuce** est un repli de cette peau à deux feuillets, externe et interne, retenu par le frein.
  - En érection, il recule souvent passivement : le feuillet interne se déplie sur la tige (réglage
    « recul » actuel).
- **Épaisseur totale peau + dartos :** 1 à 3 mm **(hypothèse, réglable)**. Aucune mesure n'a été
  trouvée.
- **Propriétés mécaniques de la peau du pénis :** aucune mesure trouvée [15]. On prendra des valeurs
  de peau fine (ordre du MPa en traction) **(hypothèse)**. L'important est la **non-linéarité**
  (souple puis raide) et la **faible résistance au plissement**.

### 1.8 Ligaments

- **Ligament suspenseur.** Il va de la face antérieure de la symphyse pubienne à la face dorsale et
  aux côtés des corps caverneux [19].
  - Il forme un faisceau triangulaire fibro-élastique bien visible en IRM [3].
  - Il **maintient l'angle de la base**. Le sectionner gagne en moyenne 2,6 cm de longueur visible
    (4 à 60 mm) [20].
- **Ligament fondiforme.** Il est plus superficiel : il part de la ligne blanche, entoure la tige
  et rejoint la cloison du scrotum [19].

### 1.9 Muscles de la racine

- **Ischiocaverneux** : ils enserrent les racines (crura).
- **Bulbospongieux** : il enserre le bulbe.
- En se contractant, ils font monter la pression au-delà de la pression artérielle. C'est la
  **phase rigide**, de plusieurs centaines de mmHg [1, 4].
- **Pour le modèle :** un curseur de « rigidité maximale », au-delà de 100 %.

---

## 2. Comment les composants sont reliés

| Interface | Nature | Traitement prévu |
|---|---|---|
| Corps caverneux ↔ corps caverneux | Cloison incomplète | Même pression ; liés en flexion (une seule poutre) |
| Corps caverneux ↔ spongieux | Spongieux dans la gouttière ventrale, tenu par le Buck | Liés en flexion ; pressions séparées |
| Albuginée ↔ fascia de Buck | Adhérence forte | Solidaires |
| Buck ↔ dartos ↔ peau | Tissu lâche | **Glissement** avec un léger rappel élastique |
| Peau ↔ gland | Fixée au sillon coronal | Attache rigide |
| Prépuce | Repli double + frein | Couche de peau repliée ; le frein limite le recul |
| Racines ↔ bassin | Attachées aux branches ischio-pubiennes | Encastrement |
| Tige ↔ pubis | Ligament suspenseur | Pivot élastique à la base : fixe l'angle au repos et en érection |
| Scrotum ↔ base ventrale | Peau continue | Déjà modélisé (physique du scrotum) |

---

## 3. Ce qui se passe pendant l'érection

### 3.1 Séquence [1, 4, 14]

1. **Repos.**
   - Le muscle lisse est contracté : peu de sang entre, les sinusoïdes sont presque vides.
   - L'albuginée est épaisse et ondulée ; la tige est molle et pend.
   - La pression de repos n'a pas été trouvée dans les sources consultées. La littérature clinique
     la situe autour de la pression veineuse, quelques mmHg à une quinzaine **(à confirmer)**.
2. **Gonflement.**
   - Le muscle lisse se relâche et le débit des artères caverneuses augmente.
   - Les sinusoïdes se remplissent ; le volume, la longueur et la largeur augmentent alors que la
     pression monte encore peu (la paroi est encore souple).
3. **Fermeture des veines (veino-occlusion).**
   - En se gonflant, les sinusoïdes écrasent contre l'albuginée les petites veines qui la
     traversent. Le sang est piégé [1].
4. **Érection complète.**
   - La pression atteint environ **100 mmHg**, à peu près la pression artérielle [4].
   - L'albuginée est dépliée et à sa taille de verrouillage ; la rigidité monte vite, avec peu de
     changement de taille.
5. **Phase rigide.**
   - Les muscles de la racine se contractent ; la pression monte à **plusieurs centaines de mmHg** [4].
   - Le spongieux et le gland gonflent aussi davantage [14].
6. **Retour au repos.** Le processus s'inverse.

### 3.2 Changement de taille

| Mesure | Repos | Érection | Source |
|---|---|---|---|
| Longueur | 9,16 cm (écart-type 1,57) | 13,12 cm (é.-t. 1,66) | [21] |
| Circonférence | 9,31 cm (é.-t. 0,90) | 11,66 cm (é.-t. 1,10) | [21] |
| Volume des corps caverneux | — | ×1,7 à ×5,0 | [22] (×2 à ×5 selon [1]) |

- La longueur étirée au repos (13,24 cm) est proche de la longueur en érection [21].
  - C'est logique : l'étirement met l'albuginée longitudinale près de son verrou.
- La **souplesse des corps caverneux** (volume gagné par mmHg) va de 0,04 à 0,17 mmHg⁻¹ d'un patient
  à l'autre [22].

### 3.3 Rigidité et flexion

- La résistance au flambage, c'est-à-dire la force axiale qui fait plier la tige, dépend [22, 23] :
  - de la pression ;
  - du rapport diamètre / longueur ;
  - du diamètre au repos ;
  - de la souplesse des corps caverneux.
- Le modèle d'Udelson traite la tige comme une colonne. Il prédit la force mesurée à 0,33 kg près
  chez 17 patients sur 21 [23].
- **Pour nous :** la raideur en flexion de la tige se déduit de la pression et de la géométrie de
  chaque section. Elle décide, avec la gravité et le ligament suspenseur, de :
  - la forme pendante au repos ;
  - l'angle et la tenue en érection partielle.

### 3.4 Ce que font les autres tissus

| Tissu | Réaction |
|---|---|
| Spongieux et gland | Gonflent, restent mous ; le gland grossit modérément |
| Fascia de Buck | Suit les corps (solidaire) |
| Peau et dartos | Glissent : au repos, la peau en excès plisse (surtout près de la base et du sillon) ; en érection, elle se tend |
| Prépuce | Recule souvent passivement ; le feuillet interne se déplie |
| Veines superficielles | Plus saillantes en érection : peau tendue et retour veineux gêné |
| Scrotum | Indépendant de l'érection ; il se contracte au froid ou pendant l'excitation (réglage « contraction » déjà présent) |

---

## 4. Comment on tire l'intérieur des paramètres actuels

Pour chaque section, le long de l'axe et à 100 % d'érection, de l'extérieur vers l'intérieur.

1. **Contour extérieur.** C'est la section actuelle, donnée par h_d, h_v, w, la forme de coupe et les
   sillons.
2. **Peau + dartos.** On retire une épaisseur e_peau, de 1 à 3 mm **(nouveau réglage)**.
3. **Fascia de Buck.** On retire une couche mince. Le compartiment dorsal (veine dorsale profonde,
   artères) se loge dans le sillon dorsal médian.
4. **Corps spongieux.** Un cercle de centre δ_s et de rayon R_s, en reprenant les paramètres actuels
   tels quels. L'urètre est une fente en son centre.
5. **Corps caverneux.** Ce qui reste du côté dorsal : deux lobes symétriques séparés par la cloison.
   - Leur contour extérieur est le contour d'albuginée verrouillée.
   - Les épaisseurs d'albuginée vont d'environ 0,8 mm en ventral à environ 2,2 mm en dorsolatéral [5].
6. **Le long de l'axe :**
   - **Avant le plan proximal :** prolongement vers la racine sous le socle.
     - Racines divergentes, attachées au bassin ; longueur cachée ≈ longueur visible [1]
       **(réglage, par défaut proportionnel)**.
     - Bulbe du spongieux sous les racines.
   - **Au gland :** les corps caverneux s'arrêtent en pointes mousses dans la concavité du gland, et
     le spongieux s'élargit pour former le gland.
7. **Courbures.**
   - Les flexions θ_p et θ_d deviennent une **différence de longueur verrouillée** entre la face
     dorsale et la face ventrale de l'albuginée, sur L_p et L_i.
   - La courbure latérale et la torsion se traitent de la même façon, côté gauche contre côté droit.
   - À 100 %, la courbure est exactement celle des paramètres. Sous 100 %, elle s'atténue
     naturellement, ce qui correspond à ce qu'on observe.
8. **Angle de la base (élévation).** Il donne la position de repos du ligament suspenseur et l'angle
   d'attache des racines.

---

## 5. Paramètres nouveaux nécessaires

Ces paramètres ne sont pas déterminés par la forme érigée.

| Paramètre | Rôle | Valeur par défaut proposée |
|---|---|---|
| **Érection** (0–100 %, avec une zone « rigide » au-delà) | Pilote la pression des corps caverneux | 100 % : modèle actuel inchangé |
| **Rapport repos / érection** (« grower ↔ shower ») | Taille de l'albuginée détendue par rapport au verrou | Moyennes de [21] : longueur ×0,70, circonférence ×0,80 |
| **Tonus au repos** | Froid, stress : rétraction supplémentaire au repos | Neutre |
| **Épaisseur peau + dartos** | Écart entre la surface visible et les corps | ≈ 2 mm (hypothèse) |
| **Longueur des racines** | Partie cachée | Proportionnelle à la longueur visible |
| **Excès de peau** | Quantité de peau au repos, donc plis et recul du prépuce | Dérivé du rapport repos / érection |

---

## 6. Ce que le modèle physique devra calculer (aperçu des étapes 3 et 4)

- **Chaque section** est une enveloppe sous pression de forme quelconque, pas un cercle.
  - Sa loi est très souple puis bloquée, et différente dans le sens circulaire et dans le sens
    longitudinal.
  - Son épaisseur et sa raideur varient autour de la section.
  - Pour une pression donnée, on en tire la taille de la section et la longueur du tronçon.
- **L'ensemble** est une poutre élastique qui suit l'axe actuel.
  - Sa raideur en flexion vient de la pression et de la géométrie de chaque section.
  - Elle est encastrée aux racines, retenue par le ligament suspenseur et soumise à la gravité.
  - Elle reste calculable en temps réel quand on bouge le curseur.
- **La peau** (étape 4) est une membrane simulée (XPBD). Elle glisse sur la surface du fascia de
  Buck, est fixée au sillon coronal et a sa propre longueur de repos ; les plis viennent de son
  excès.
- **Vérifications attendues :**
  - à 100 %, on retrouve la surface actuelle à moins de 0,1 mm près ;
  - avec les réglages par défaut, les rapports repos / érection retombent sur les moyennes de [21] ;
  - la tige pend au repos, tient en érection, et sa courbure s'atténue quand l'érection baisse.

---

## 7. Incertitudes à garder en tête

- Les **propriétés mécaniques** des tissus varient d'un facteur 10 à 20 selon les études [9].
  - On réglera le modèle pour retrouver des comportements observés (tailles, angles, pressions),
    pas pour coller à une valeur de module.
- **Aucune mesure** n'a été trouvée pour :
  - l'épaisseur et la raideur de la peau et du dartos du pénis ;
  - la pression de repos.
- Le chiffre d'amincissement de l'albuginée (2 → 0,5 mm) reste **à confirmer**.
- L'IRM [3] date de 1989 (0,5 T). Elle sert pour la disposition des tissus, pas pour des cotes
  précises.

---

## Sources

1. A. Spitz, *The Penis Book* (2018), chap. 1. Dossier `ref/`.
2. BU Sexual Medicine, *Male Genital Anatomy* — https://www.bumc.bu.edu/sexualmedicine/physicianinformation/male-genital-anatomy
3. L. Satragno, C. Martinoli, G. Cittadini, « Magnetic resonance imaging of the penis: normal anatomy », *Magn. Reson. Imaging* 7 (1989) 95–100. Dossier `ref/`.
4. Physiologie de l'érection, NCBI Bookshelf — https://www.ncbi.nlm.nih.gov/books/NBK513278/ ; Endotext, *Medical and surgical therapy of erectile dysfunction* — https://www.endotext.org/wp-content/uploads/pdfs/medical-and-surgical-therapy-of-erectile-dysfunction.pdf
5. Hsu et al., « Anatomy and strength of the tunica albuginea: its relevance to penile prosthesis extrusion », *J Urol* (1994) — https://pubmed.ncbi.nlm.nih.gov/8158761/
6. Brock et al., « The anatomy of the tunica albuginea in the normal penis and Peyronie's disease », *J Urol* 157 (1997) 276–81 — https://pubmed.ncbi.nlm.nih.gov/8976279/
7. D. A. Kelly, « Expansion of the tunica albuginea during penile inflation », *J Exp Biol* 202 (1999) — https://cob.silverchair.com/jeb/article/202/3/253/8009/Expansion-of-the-tunica-albuginea-during-penile ; Kelly 2007 — https://nasw.org/users/DianeAKelly/Research_files/Kelly2007.pdf
8. Wikipedia, *Tunica albuginea (penis)* — https://en.wikipedia.org/wiki/Tunica_albuginea_(penis)
9. « A review of the experimental methods and results of testing the mechanical properties of tunica albuginea », *J Med Eng Technol* (2024) — https://pubmed.ncbi.nlm.nih.gov/38236639/
10. Chuang et al. (poster APAMSA 2022) — https://www.apamsa.org/wp-content/uploads/2022/06/Copy-of-2022-64-Chuang.pdf ; étude porcine, *IJIR* (2021) — https://link.springer.com/article/10.1038/s41443-021-00439-2
11. Bitsch et al., « The elasticity and the tensile strength of tunica albuginea of the corpora cavernosa », *J Urol* (1990) — https://pubmed.ncbi.nlm.nih.gov/2304187/
12. « Biomechanical simulation of Peyronie's disease » — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7984921/
13. « The biomechanics of erections: two versus one compartment pressurization » — https://experts.umn.edu/en/publications/the-biomechanics-of-erections-two-versus-one-compartment-pressuri/
14. Revue PMC sur l'hémodynamique de l'érection — https://pmc.ncbi.nlm.nih.gov/articles/PMC2396202
15. Wikipedia, *Dartos fascia* — https://en.wikipedia.org/wiki/Dartos_fascia
16. Wikipedia, *Buck's fascia* — https://en.wikipedia.org/wiki/Buck%27s_fascia ; BU [2]
17. Étude histologique du dartos, *Asian J Androl* (2023) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10521954
18. Elsevier, *Subcutaneous tissue of penis* — https://www.elsevier.com/resources/anatomy/cross-section-of-clitoris-penis/body-of-penis/subcutaneous-tissue-of-penis/16276
19. Wikipedia, *Suspensory ligament of penis* — https://en.wikipedia.org/wiki/Suspensory_ligament_of_penis
20. Étude sur 16 cadavres, section du ligament suspenseur — https://www.pubmed.gov/29489230/
21. Veale et al., « Am I normal? A systematic review and construction of nomograms for flaccid and erect penis length and circumference in up to 15 521 men », *BJU Int* (2015) — https://pubmed.ncbi.nlm.nih.gov/25487360/
22. Udelson et al., « Engineering analysis of penile hemodynamic and structural-dynamic relationships », partie I, *IJIR* (1998) — https://www.nature.com/articles/3900310
23. Udelson et al., partie II (flambage), *IJIR* (1998) — https://link.springer.com/article/10.1038/sj.ijir.3900311
24. Linder-Ganz, Gefen, Elad, Chen, « A three-dimensional model of the penis for analysis of tissue stresses during normal and abnormal erection », *Ann NY Acad Sci* (2007) — https://cdn.southampton.ac.uk/assets/imported/transforms/content-block/UsefulDownloads_Download/53EC8E6C85724AEB8433F8A9A378DE2F/CR_linder-ganz%20et%20al.%202007.pdf
