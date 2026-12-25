# Fiche du modèle : PatchCore pour le contrôle qualité (V4)

## En bref

| | |
|---|---|
| Tâche | Détecter et localiser des défauts visuels sur des pièces industrielles |
| Méthode | PatchCore : distance au plus proche patch normal d'une banque de mémoire |
| Réseau | ResNet-18 pré-entraîné ImageNet (`IMAGENET1K_V1`), **gelé**, couches `layer2` + `layer3` |
| Données d'apprentissage | Pièces sans défaut uniquement (`train_normal`) ; aucun défaut n'est vu par la banque |
| Sorties | Un score d'anomalie par image (maximum de la carte 28 × 28) et une carte de chaleur 224 × 224 |
| Décision | Rejeter si `score >= seuil` ; un seuil par catégorie, déterminé au coût métier sur la validation |
| Version | V4 (coreset à 5 %), release v0.2.0 ; API FastAPI, image Docker PyTorch CPU |
| Latence CPU | 58 à 78 ms par image (8 threads, médiane), contre 95 à 131 ms en V3 |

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
   5 % par un coreset glouton (k-center), une banque par catégorie. La V3 gardait 10 % ;
   la V4 divise la banque par deux pour accélérer la recherche du plus proche voisin.
4. Pour une nouvelle image, chaque patch reçoit la distance à son plus proche voisin dans la
   banque. Le score image est le maximum ; la carte de chaleur est la carte 28 × 28
   agrandie en 224 × 224 puis lissée par un flou gaussien (σ = 4, fixé à l'avance).

## Évaluation

**Protocole** : 3 catégories de MVTec AD (`carpet`, `hazelnut`, `screw`), 14 folds où un
type de défaut est tenu à l'écart de l'apprentissage et de la validation. Les chiffres
ci-dessous sont des moyennes des folds sur `test_unseen`, c'est-à-dire sur des défauts
jamais vus.

| Mesure (coreset 5 %) | carpet | hazelnut | screw | Moyenne |
|---|---|---|---|---|
| AUROC image | 0,971 | 1,000 | 0,968 | 0,978 |
| AUPRO@0,3 | 0,947 | 0,930 | 0,974 | 0,950 |
| AUPRO@0,05 | 0,780 | 0,752 | 0,851 | 0,795 |
| Régions de défaut trouvées (≥ 1 pixel au-dessus du seuil à 5 % de fausses alarmes) | 0,939 | 0,932 | 1,000 | 0,959 |

Avec le coreset à 10 % (V3), les mêmes mesures étaient à 0,003 près. Le bootstrap apparié
des AUROC ne montre aucune différence entre les deux banques
(`reports/bootstrap_diff_v3-localisation-8n_vs_v4-coreset-0.05.csv`).

**Décision au coût**, hypothèse principale p = 1 %, rapport de coût 50 (k ≈ 0,5) :
FNR 0,130 et FPR 0,058 sur `test_unseen` ; FNR 0,172 et FPR 0,058 sur `test_seen`. Le
coût est le même qu'en V3 (0,123 contre 0,131 sur `test_unseen`), mais le compromis a
changé : en V3, FNR 0,064 et FPR 0,099.

Les AUROC image ont des intervalles de confiance par bootstrap (`reports/bootstrap_*.csv`) ;
les taux du seuil n'en ont pas encore. La stabilité du seuil de production est mesurée
par `reports/threshold_stability.csv` (voir les limites).

## Modèle de production

Le modèle servi par l'API n'est pas celui d'un fold : une banque par catégorie est
construite avec davantage de données (`splits/<catégorie>/production.json`).

- **Banque** : 80 % de `train/good` et 60 % de `test/good`, coreset 5 % (environ 52 Mo
  pour les trois catégories, contre 103 Mo en V3).
- **Seuil** : déterminé avec la même règle de coût (p = 1 %, rapport 50) sur 20 % de
  `train/good`, 40 % de `test/good` et toutes les images de défaut.

| Catégorie | Seuil | FNR | FPR | FPR sur les pièces de `test/good` |
|---|---|---|---|---|
| carpet | 1,268 | 0,056 | 0,015 | 0,091 (1 sur 11) |
| hazelnut | 2,424 | 0,014 | 0,000 | 0,000 (0 sur 16) |
| screw | 1,588 | 0,227 | 0,000 | 0,000 (0 sur 16) |

Artefacts construits au commit `d27161e`, publiés dans la release v0.2.0. La construction
est reproductible : deux constructions au même commit donnent exactement les mêmes seuils.

Ces taux sont mesurés sur les images qui ont servi à déterminer le seuil : ils sont
optimistes. Les estimations sur des défauts jamais vus restent celles des folds
(section Évaluation).

**Calcul sur CPU.** L'image Docker utilise PyTorch CPU, à la même version (2.11.0) que
les évaluations faites sur GPU. Les scores diffèrent d'environ 5 × 10⁻⁵ (1,59460 sur GPU
contre 1,59464 sur CPU pour `screw/thread_side/000`) : une décision ne pourrait changer
que pour une pièce dont le score tombe à moins de 10⁻⁴ du seuil.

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
  5,8 % des défauts inconnus tombent pourtant dans cet écart, sous le seuil (7,3 % en V3).
- **Seuils de production optimistes.** Leurs taux sont mesurés sur leur propre
  validation. Sur `carpet`, le FPR global de 1,5 % cache 9,1 % de fausses alarmes sur les
  pièces de `test/good` ; sur `screw`, 23 % des vis défectueuses de cette validation
  restent déjà sous le seuil.
- **Seuil de `screw` instable avec le coreset à 5 %.** Sur 1 000 validations tirées au
  hasard, avec le modèle fixe, 44 % des seuils choisissent la stratégie « zéro fausse
  alarme » et 56 % une stratégie qui accepte quelques fausses alarmes. Avec le coreset à
  10 %, la même mesure donne 0,5 % : le seuil était stable. Les deux stratégies coûtent
  presque autant, et la banque plus petite les a mises à égalité. Sur les folds de test,
  le seuil de screw laisse passer 26 % des vis défectueuses (3 % en V3, mais avec 19 % de
  fausses alarmes). Ce compromis n'est « optimal » que sous l'hypothèse de coût k ≈ 0,5.
- **Coûts et prévalence supposés.** p et le rapport de coût sont des hypothèses documentées,
  à remplacer par les données qualité de l'usine.
- **Écart à l'article.** La banque inclut 40 % des images de `test/good`, pour supprimer un
  raccourci de provenance découvert sur la V1 ; l'article n'utilise que `train/good`.
  Réseau plus petit que dans l'article (ResNet-18 au lieu de WideResNet-50), images
  redimensionnées directement en 224 × 224 (l'article redimensionne en 256 puis recadre
  au centre), et score image sans la repondération par les voisins de la banque.

## Ce qu'il faudrait avant un déploiement réel

- Une règle de seuil plus robuste que le minimum du coût sur une petite validation :
  par exemple une contrainte explicite (« au plus 10 % de défauts manqués »), ou la
  médiane des seuils obtenus par bootstrap. À évaluer sur les 14 folds avant adoption.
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
