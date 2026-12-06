# Deuxième bibliothèque de textures de peau

Ouvrir carnations/comparaison.png pour choisir une palette. Les lignes vont du plus clair au plus foncé. Chaque ligne propose quatre sous-tons. Chaque case présente quatre extraits à la même échelle, en couleur brute. Le numéro correspond au préfixe du dossier dans carnations/.

## Pour Claude

Charger les quatre PNG de la palette choisie comme couleurs de base sRGB. Chaque zone dispose aussi d'une normale tangentielle OpenGL (+Y) et d'une rugosité à lire en données linéaires. Ces deux cartes sont communes à toutes les palettes d'une même zone. Les tuiles de 512 × 512 se répètent dans les deux directions. Commencer avec une intensité de normale faible. Vérifier la couture UV, l’échelle du grain et la transition entre zones sur le modèle sous un éclairage fixe.

Les quatre grains proviennent d'un atlas synthétique conservé dans sources/. Les couleurs s'inspirent visuellement des références photographiques du projet. Les valeurs de palettes.csv sont des cibles artistiques sRGB. Relief et rugosité sont des approximations dérivées de l'atlas. La comparaison sur le maillage reste à faire lors de l'intégration.
