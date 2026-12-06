# Pistes en attente

## Cœur physique : calcul au repos lent (0 % d'érection)

État au 6 décembre 2026 : J met environ 100 s au repos (8 passes tige ↔ sac), le modèle par
défaut environ 57 s (5 passes). Chaque passe coûte 10 à 20 s (peau unique, sac, peau de la tige).

Cause : au repos, la tige s'enfonce peu à peu dans un sac qui cède sous elle ; d'une passe à
l'autre elle glisse toujours dans le même sens au lieu de trouver tout de suite son appui. La
sous-relaxation d'Aitken (`_coupler_coeur`, `modele.py`) prend ce glissement pour une instabilité
et garde de petits pas.

Essais sans gain général (code mis de côté, non commité) :

| Essai | J à 0 % | Défaut à 0 % |
|---|---|---|
| Sac posé sur la verge sans le prépuce dessiné (comme la construction finale), sac de la dernière passe réutilisé | 62 s | 174 s |
| Sac moins précis tant que la tige est loin de l'accord | 102 s | 54 s |
| Pas qui grandit quand la tige glisse dans le même sens | plus lent | plus lent |

Écarts de forme entre ces variantes : quelques millimètres au bout de la tige, sous la
tolérance d'accord (0,05 rad) ; pas de différence visible attendue.

Piste : traiter la cause (le sac qui cède passe après passe), par exemple une forme de départ du
sac qui ne suit pas la verge à chaque passe, ou une résolution conjointe tige + sac.

## Textures de peau : suites possibles

- Le gland est lu sur sa surface en place : son grain se dilate un peu quand l'érection change
  (la peau de la verge, elle, est dépliée et ne glisse pas).
- Liseré fin de stries à la jonction verge–sac, là où le cylindre déplié de la verge se resserre
  vers la racine ; peu visible avec les vraies textures.
- Rendu à 0 % (verge au repos) non comparé en détail : le damier a été vérifié en érection,
  prépuce rétracté / au repos / avancé.
