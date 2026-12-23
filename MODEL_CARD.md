# Fiche du modèle : PatchCore pour le contrôle qualité (V3)

## En bref

| | |
|---|---|
| Tâche | Détecter et localiser des défauts visuels sur des pièces industrielles |
| Méthode | PatchCore : distance au plus proche patch normal d'une banque de mémoire |
| Réseau | ResNet-18 pré-entraîné ImageNet (`IMAGENET1K_V1`), **gelé**, couches `layer2` + `layer3` |
| Données d'apprentissage | Pièces sans défaut uniquement (`train_normal`) ; aucun défaut n'est vu par la banque |
| Sorties | Un score d'anomalie par image (maximum de la carte 28 × 28) et une carte de chaleur 224 × 224 |
| Décision | Rejeter si `score >= seuil` ; un seuil par catégorie, déterminé au coût métier sur la validation |
| Version | V3, branche `feat/v3-localisation` |

## Usage prévu

- **Prévu pour** : aider un opérateur à trier des pièces d'un produit connu, photographiées
  dans des conditions proches de celles de l'apprentissage, en signalant les pièces suspectes
  et la zone à vérifier.
- **Pas prévu pour** : décider seul du rebut sans contrôle humain ; un produit ou un éclairage
  différent sans reconstruire la banque ; un usage commercial avec les données MVTec AD
  (licence non commerciale).

## Fonctionnement

1. Chaque image est redimensionnée en 224 × 224 et normalisée comme pour ImageNet.
2. Les cartes de features de `layer2` et `layer3` sont lissées (moyenne 3 × 3), mises à la
   même taille (28 × 28) et concaténées : 384 valeurs par patch.
3. La banque contient les patchs de toutes les images sans défaut de `train_normal`, réduite à
   10 % par un coreset glouton (k-center), une banque par catégorie.
4. Pour une nouvelle image, chaque patch reçoit la distance à son plus proche voisin dans la
   banque. Le score image est le maximum ; la carte de chaleur est la carte 28 × 28
   agrandie en 224 × 224 puis lissée par un flou gaussien (σ = 4, fixé à l'avance).

## Évaluation

**Protocole** : 3 catégories de MVTec AD (`carpet`, `hazelnut`, `screw`), 14 folds où un
type de défaut est tenu à l'écart de l'apprentissage et de la validation. Les chiffres
ci-dessous sont des moyennes des folds sur `test_unseen`, c'est-à-dire sur des défauts
jamais vus.

| Mesure | carpet | hazelnut | screw | Moyenne |
|---|---|---|---|---|
| AUROC image | 0,969 | 1,000 | 0,955 | 0,973 |
| AUPRO@0,3 | 0,949 | 0,928 | 0,974 | 0,952 |
| AUPRO@0,05 | 0,783 | 0,751 | 0,851 | 0,798 |
| Régions de défaut trouvées (≥ 1 pixel au-dessus du seuil à 5 % de fausses alarmes) | 0,939 | 0,932 | 1,000 | 0,959 |

**Décision au coût**, hypothèse principale p = 1 %, rapport de coût 50 (k ≈ 0,5) :
FNR 0,064 et FPR 0,099 sur `test_unseen` ; FNR 0,088 et FPR 0,099 sur `test_seen`.

Les AUROC image ont des intervalles de confiance par bootstrap (`reports/bootstrap_*.csv`) ;
les taux du seuil n'en ont pas encore.

## Limites et risques connus

- **Défauts peu contrastés.** Les fils sombres et fins sur `carpet` sont souvent manqués :
  le pic de la carte de chaleur tombe sur le fil, mais reste sous le seuil (4 fils sur 19 non signalés,
  AUPRO@0,05 de 0,438 sur `carpet/thread`). Les prolongements fins des fissures de
  `hazelnut` sont aussi mal couverts.
- **Sensibilité à la position sur les textures.** Sur `carpet`, 55 % des pics des tapis sans défaut
  tombent à moins de 16 px du bord (26,5 % attendus au hasard), et les cinq plus suspects
  au même coin. Une de ces images porte une vraie fibre libre ; les quatre autres n'ont rien
  de visible. Leurs scores recouvrent ceux des fils manqués. La cause n'est pas tranchée
  (prise de vue, remplissage par des zéros dans le lissage 3 × 3). Aucun effet de ce type
  sur `hazelnut` et `screw`.
- **Scores non comparables entre catégories.** Les seuils vont d'environ 1,3 (carpet) à
  2,6 (hazelnut) : il faut un seuil par produit.
- **Petits ensembles d'évaluation.** 11 à 16 pièces sans défaut par fold de test : une pièce de
  plus ou de moins fait bouger un FPR de 6 à 9 points.
- **Validation trop petite pour certains seuils.** Sur `hazelnut`, la validation est
  parfaitement séparée : le seuil tombe au milieu de l'écart entre les scores des pièces
  sans défaut et ceux des pièces défectueuses, quelles que soient les hypothèses de coût.
  7,3 % des défauts inconnus tombent pourtant dans cet écart, sous le seuil.
- **Coûts et prévalence supposés.** p et le rapport de coût sont des hypothèses documentées,
  à remplacer par les données qualité de l'usine.
- **Écart à l'article.** La banque inclut 40 % des images de `test/good`, pour supprimer un
  raccourci de provenance découvert sur la V1 ; l'article n'utilise que `train/good`.
  Réseau plus petit que dans l'article (ResNet-18 au lieu de WideResNet-50), images
  redimensionnées directement en 224 × 224 (l'article redimensionne en 256 puis recadre
  au centre), et score image sans la repondération par les voisins de la banque.

## Ce qu'il faudrait avant un déploiement réel

- Plus de pièces défectueuses en validation, ou un seuil plus prudent quand la validation
  est parfaitement séparée : aujourd'hui, le seuil tombe au milieu de l'écart entre les
  scores des pièces sans défaut et ceux des pièces défectueuses ; le placer plus près des
  pièces sans défaut rattraperait les défauts nouveaux qui tombent dans cet écart.
- Une ablation de l'effet de coin (redimensionner à 256 puis centre 224, ou
  `count_include_pad=False`).
- Des intervalles de confiance sur les taux de décision. Les FNR et FPR du seuil sont
  aujourd'hui donnés comme des valeurs exactes, mais ils sont mesurés sur de petits
  ensembles : 11 à 16 pièces sans défaut et une vingtaine de pièces défectueuses par fold.
  Une seule pièce de plus ou de moins fait bouger un FPR de 6 à 9 points. Un bootstrap,
  comme celui déjà fait pour l'AUROC, donnerait une fourchette pour chaque taux et dirait
  si l'écart entre `test_seen` et `test_unseen` est réel ou dû au hasard.
- Une surveillance en production : part des pièces rejetées et dérive des scores des pièces
  sans défaut, pour détecter un changement d'éclairage ou de produit.

## Données et licence

MVTec AD, licence CC BY-NC-SA 4.0 (usage non commercial). Les images ne sont pas
redistribuées dans le dépôt ; les figures de `reports/figures/` en sont dérivées et suivent
la même licence.
