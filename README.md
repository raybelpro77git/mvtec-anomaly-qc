# Contrôle qualité industriel par détection d'anomalies (MVTec AD)

Détecter et localiser des défauts sur des pièces industrielles **jamais vus pendant
l'entraînement**, puis transformer le score du modèle en décision d'usine (accepter ou
rejeter) au moindre coût.

**Résultat principal (V4, PatchCore allégé) :** sur des types de défauts tenus à
l'écart de tout l'apprentissage, le modèle localise les défauts avec une AUPRO@0,3 de
**0,950**. Avec le seuil qui minimise le coût métier sur la validation (hypothèse : 1 %
de pièces défectueuses, un défaut manqué coûtant 50 fois une fausse alarme), il manque
**13,0 %** des pièces défectueuses pour **5,8 %** de fausses alarmes sur le test.

**Optimisation (V4) :** une banque de mémoire deux fois plus petite rend la prédiction
sur CPU **1,6 à 1,8 fois plus rapide** (58 à 78 ms par image), sans perte de tri
détectable. Elle a un effet secondaire, mesuré et documenté : le seuil de `screw`
devient instable ([voir plus bas](#optimisation-embarquée-v4)).

**Déploiement :** le modèle est servi par une API FastAPI, emballée dans une image
Docker (PyTorch CPU), avec une page de démo qui affiche la décision et la carte de
chaleur ([voir plus bas](#déploiement--api-docker-et-démo)).

![Cartes de chaleur PatchCore sur hazelnut, type de défaut crack tenu à l'écart](reports/figures/heatmaps_hazelnut_crack.jpg)

*De gauche à droite : image ; masque du défaut, c'est-à-dire la zone du défaut
coloriée à la main par MVTec (contour vert) ; carte de chaleur de PatchCore. Contour
blanc : seuil à 5 % de fausses alarmes par pixel ; croix : pic de la carte. Ici, les 18
noisettes fissurées sont signalées et le pic tombe sur la fissure. Dernière ligne : la
noisette sans défaut la plus suspecte.*

---

## Sommaire

- [Le problème](#le-problème)
- [Données et protocole](#données-et-protocole)
- [Versions et résultats](#versions-et-résultats)
- [Localisation des défauts (V3)](#localisation-des-défauts-v3)
- [Seuil de décision au coût métier](#seuil-de-décision-au-coût-métier)
- [Optimisation embarquée (V4)](#optimisation-embarquée-v4)
- [Déploiement : API, Docker et démo](#déploiement--api-docker-et-démo)
- [Limites connues](#limites-connues)
- [Reproduire les résultats](#reproduire-les-résultats)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Licence et attribution](#licence-et-attribution)

## Le problème

Sur une ligne de production, les pièces défectueuses sont rares et leurs défauts sont
variés : on ne peut pas réunir des exemples de tous les défauts possibles avant de
déployer. Un bon système doit donc reconnaître **ce qui n'est pas normal**, y compris un
défaut qu'il n'a jamais vu, et montrer **où** il se trouve pour que l'opérateur puisse
vérifier.

Ce projet mesure honnêtement cette capacité, compare un classifieur supervisé à une
méthode de détection d'anomalies, puis va jusqu'à la décision : déterminer le seuil qui
minimise le coût, quand un défaut manqué coûte bien plus cher qu'une fausse alarme mais
que les défauts sont rares.

## Données et protocole

**Données.** [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), trois
catégories choisies pour leur diversité : `carpet` (texture), `hazelnut` (objet naturel)
et `screw` (petit objet métallique, défauts fins). Les images ne sont pas dans le dépôt
(licence non commerciale, voir plus bas).

**Protocole : un type de défaut tenu à l'écart.** Pour chaque catégorie, on fait un fold
par type de défaut, soit **14 folds** (carpet 5, hazelnut 4, screw 5). Dans chaque fold,
un type de défaut est retiré de l'entraînement **et** de la validation, et n'apparaît
que dans `test_unseen`. Les autres types servent à l'entraînement (V1), à la validation
et à `test_seen`. On mesure ainsi ce qui compte en usine : la performance face à un
défaut nouveau.

| Ensemble | Contenu |
|---|---|
| `train_normal` | 80 % de `train/good` + 40 % de `test/good` |
| `val_normal`, `val_defect` | 20 % de `train/good` + 20 % de `test/good` ; 20 % des types connus |
| `test_seen` | 20 % des types connus + 40 % de `test/good` |
| `test_unseen` | tout le type tenu à l'écart + les mêmes 40 % de `test/good` |

**Un raccourci découvert, puis corrigé.** Dans MVTec AD, le dossier `train/` ne
contient que des pièces sans défaut, et le dossier `test/` contient à la fois des pièces
sans défaut (`test/good`) et **toutes** les pièces défectueuses. Le premier découpage
prenait les pièces sans défaut d'entraînement et de validation uniquement dans
`train/good`. Or les images des deux dossiers n'ont pas tout à fait la même luminosité,
dans les trois catégories. Le classifieur de la V1 a donc appris à reconnaître **le
dossier d'origine** de l'image, pas le défaut : « vient de `test/` » voulait dire
« défectueuse ».

La validation n'a rien montré : elle avait le même biais que l'entraînement, et
affichait une AUROC de 1,00. L'alerte est venue du test : AUROC `test_seen` de 0,59 à
0,62 seulement, parce que les pièces sans défaut de `test/good` y étaient notées comme
défectueuses presque à coup sûr (score moyen 1,000).

La correction : les pièces de `test/good` sont réparties 40 / 20 / 40 entre
entraînement, validation et test. Le dossier d'origine ne dit plus rien de l'étiquette,
et la validation contient désormais des pièces sans défaut de `test/good`, ce qui lui
permettrait de repérer un tel raccourci. Après correction, sur le même fold, l'AUROC
`test_seen` remonte à 1,00.

**Incertitude.** Les ensembles de test sont petits (11 à 16 pièces sans défaut par fold).
Chaque AUROC est donnée avec un intervalle de confiance à 95 % par bootstrap stratifié,
et les comparaisons entre versions utilisent un bootstrap **apparié** sur les mêmes
pièces.

**Traçabilité.** Chaque run est enregistré dans MLflow avec le commit git, l'état du
dépôt (`git_dirty`) et l'empreinte SHA-256 du fichier de split. Les splits sont des
fichiers JSON versionnés dans `splits/`.

## Versions et résultats

AUROC image, moyenne des 14 folds.

| Version | Méthode | AUROC `test_seen` | AUROC `test_unseen` |
|---|---|---|---|
| V1 (gelée) | ResNet-18 ImageNet gelé + tête de classification (ablation) | 0,864 | 0,836 |
| V1 | ResNet-18 ImageNet affiné, classifieur supervisé bon / défectueux, 3 seeds | 0,995 | 0,959 |
| V2 | PatchCore : ResNet-18 gelé, banque de patchs normaux, coreset 10 % | 0,984 | **0,973** |
| V3 | V2 + cartes de chaleur évaluées sur les masques + seuil au coût | 0,984 | **0,973** |
| V4 | V3 avec un coreset à 5 % (modèle de production) | 0,984 | **0,978** |

**V1 → V2.** Le classifieur supervisé apprend les défauts : il est presque parfait sur
les types qu'il a vus (0,995), mais perd 3,6 points sur un type nouveau (0,959).
PatchCore n'apprend que ce qui est normal : il ne voit **aucun** défaut pendant
l'apprentissage, donc pour lui tous les défauts de test sont nouveaux, ceux de
`test_seen` comme ceux de `test_unseen`. Le petit écart entre ses deux scores (0,984 et
0,973) vient seulement de la difficulté des types tirés dans chaque ensemble. Le
découpage seen / unseen sert ici à comparer les deux versions sur les mêmes images.

Sur `test_unseen`, la question qui compte en usine, PatchCore gagne en moyenne +0,014.
Le gain n'est significatif que sur 2 folds sur 14 (`carpet/color` +0,144 et
`carpet/thread` +0,179, intervalles au-dessus de 0), et aucune différence n'est
significative sur `test_seen`. Conclusion prudente : PatchCore fait au moins aussi bien
que le classifieur, **sans aucune image de défaut**, et gagne nettement là où le
classifieur échoue.

Par catégorie, sur `test_unseen` : V1 0,924 / 1,000 / 0,960 et V2 0,969 / 1,000 / 0,955
(carpet / hazelnut / screw).

Détails : `reports/bootstrap_*.csv`.

## Localisation des défauts (V3)

La V3 garde le modèle de la V2 (même AUROC image, différence nulle sur les 28 lignes de
comparaison) et évalue **où** il voit le défaut, en comparant ses cartes de chaleur aux
masques de MVTec.

| Mesure, `test_unseen` | carpet | hazelnut | screw | Moyenne |
|---|---|---|---|---|
| AUPRO@0,3 | 0,949 | 0,928 | 0,974 | **0,952** |
| AUPRO@0,05 (exigeant) | 0,783 | 0,751 | 0,851 | **0,798** |
| Régions de défaut trouvées (≥ 1 pixel au-dessus du seuil à 5 % de fausses alarmes) | 0,939 | 0,932 | 1,000 | **0,959** |
| AUROC pixel | | | | 0,991 |

- **AUPRO** : PatchCore produit pour chaque image une **carte de chaleur**, où chaque
  pixel reçoit sa distance au patch normal le plus proche. On allume les pixels qui
  dépassent un seuil, puis on mesure, pour chaque défaut, la part de son masque que ces
  pixels couvrent. L'AUPRO est la moyenne de cette couverture sur tous les seuils qui
  laissent moins de 30 % (ou 5 %) de fausses alarmes sur les pixels normaux. Un petit
  défaut compte autant qu'un grand, contrairement à l'AUROC pixel, presque saturée ici.
- **Régions de défaut trouvées** : part des régions de défaut (8-connexité, convention
  MVTec) dont au moins un pixel de la carte de chaleur dépasse le seuil à 5 % de fausses
  alarmes. Elle dit si le modèle a pointé le bon endroit, pas quelle part du défaut il
  couvre : c'est pourquoi elle est plus haute que l'AUPRO@0,05.
- Repère : l'article PatchCore rapporte 93,5 d'AUPRO sur tout MVTec avec un
  WideResNet-50. Ce n'est pas le même protocole (types connus, autres catégories), ce
  n'est donc qu'un ordre de grandeur.

**Le point faible, montré sans le cacher.**

![Cartes de chaleur PatchCore sur carpet, type de défaut thread tenu à l'écart](reports/figures/heatmaps_carpet_thread.jpg)

*Mêmes colonnes que plus haut (image, masque, carte de chaleur) ; l'échelle de couleur
est propre à chaque catégorie, ne pas comparer les couleurs entre les deux figures. Les
fils sombres et fins (`thread/001`, `thread/009`) ne sont pas signalés : le pic tombe
bien sur le fil, mais reste sous le seuil. Le fil clair (`thread/000`) est signalé
franchement. Dernière ligne : le tapis sans défaut le plus suspect, avec un point chaud
dans un coin (voir les limites).*

## Seuil de décision au coût métier

Une usine ne lit pas une AUROC, qui résume tous les seuils possibles : elle prend une
décision pour chaque pièce. Si son score d'anomalie atteint le seuil (`score >= seuil`),
la pièce est rejetée (écartée ou envoyée en contrôle manuel) ; sinon, elle est acceptée.
Le seuil est déterminé de façon à minimiser le coût moyen par pièce :

```
coût = rapport × p × FNR + (1 − p) × FPR
```

avec `p` la part de pièces défectueuses en production et `rapport` le coût d'un défaut
manqué divisé par celui d'une fausse alarme. Le seuil est déterminé **sur la
validation** (qui ne contient jamais le type tenu à l'écart), puis figé et appliqué au
test.

Hypothèse principale : **p = 1 %, rapport = 50**.

| | FNR (défauts manqués) | FPR (fausses alarmes) | Coût |
|---|---|---|---|
| V3 (coreset 10 %), `test_seen` | 0,088 | 0,099 | 0,142 |
| V3 (coreset 10 %), `test_unseen` | 0,064 | 0,099 | 0,131 |
| V4 (coreset 5 %), `test_seen` | 0,172 | 0,058 | 0,144 |
| V4 (coreset 5 %), `test_unseen` | **0,130** | **0,058** | **0,123** |

Le coût est le même pour les deux versions, mais le compromis a changé : la V4 manque
plus de défauts et fait moins de fausses alarmes. L'explication est détaillée dans la
section [V4](#le-seuil-de-screw-devient-instable).

- Le seuil ne dépend que de `k = rapport × p / (1 − p)` (ici k ≈ 0,5). La grille de
  sensibilité, 9 hypothèses de k = 0,05 à 10,5, le confirme : deux hypothèses de même k
  donnent exactement les mêmes seuils.
- **Ce que dit k.** Sur 1 000 pièces, p = 1 % donne 10 pièces défectueuses et 990 sans
  défaut. Un défaut manqué coûte 50 fois une fausse alarme, mais les pièces sans défaut
  sont 99 fois plus nombreuses : au total, les fausses alarmes pèsent environ deux fois
  plus (990 contre 10 × 50 = 500). C'est ce que mesure k : sous 1, la règle protège
  d'abord les pièces sans défaut et garde le seuil haut ; au-dessus de 1, elle baisse le
  seuil pour rattraper plus de défauts.
- Le seuil a été déterminé avec les seuls types de défauts connus, et il tient face au
  type tenu à l'écart : pas plus de défauts manqués sur `test_unseen` que sur
  `test_seen`, en V3 (0,064 contre 0,088) comme en V4 (0,130 contre 0,172).
- Sur hazelnut, la validation est parfaitement séparée : le coût ne départage aucune
  hypothèse et le seuil reste le même pour tout k. Une validation plus grande serait
  nécessaire en production.

Détails par fold et par hypothèse : `reports/threshold_v3.csv` et
`reports/threshold_v4-coreset-0.05.csv`.

## Optimisation embarquée (V4)

Objectif : rendre le modèle plus rapide et plus léger sur CPU, sans perdre en qualité,
et le prouver.

**Où va le temps.** Le script `benchmark_latency.py` chronomètre chaque étape d'une
prédiction sur CPU (8 threads, médiane de 30 appels après 5 d'échauffement). Avec la
banque de la V3, la recherche du plus proche voisin prend **58 à 71 %** du temps : chacun
des 784 patchs de l'image est comparé à tous les patchs de la banque, soit environ
20 millions de distances pour hazelnut. Le ResNet-18 ne prend que 9 ms. Accélérer le
réseau aurait donc peu servi : le levier, c'était la taille de la banque.

**Une banque deux fois plus petite.** Le coreset garde 5 % des patchs au lieu de 10 %.

| | carpet | hazelnut | screw |
|---|---|---|---|
| Patchs dans la banque | 18 894 → 9 447 | 26 420 → 13 210 | 22 030 → 11 015 |
| Étape distances (ms) | 54,6 → 16,5 | 90,6 → 35,1 | 73,2 → 30,1 |
| Prédiction complète (ms) | 94,5 → 58,4 | 130,5 → 78,3 | 103,5 → 58,8 |
| Fichier `memory.pt` (Mo) | 29 → 14,5 | 40 → 20,3 | 34 → 16,9 |

- Les distances vont **2,5 à 3,3 fois plus vite**, pas seulement 2 fois. Hypothèse, non
  prouvée : une banque plus petite tient mieux dans la mémoire cache du processeur.
- La prédiction complète gagne « seulement » 1,6 à 1,8 fois : le reste du calcul ne
  change pas. Sur carpet, le décodage de l'image (29,6 ms) devient même l'étape la plus
  lente.
- Deux mesures identiques peuvent différer d'environ 10 % (bruit de la machine) : seuls
  des gains nettement plus grands sont retenus.

**La qualité du tri ne bouge pas.** Moyennes des folds sur `test_unseen` :

| | carpet | hazelnut | screw | Moyenne |
|---|---|---|---|---|
| AUROC image (10 % → 5 %) | 0,969 → 0,971 | 1,000 → 1,000 | 0,955 → 0,968 | 0,973 → 0,978 |
| AUPRO@0,3 | 0,949 → 0,947 | 0,928 → 0,930 | 0,974 → 0,974 | 0,952 → 0,950 |
| AUPRO@0,05 | 0,783 → 0,780 | 0,751 → 0,752 | 0,851 → 0,851 | 0,798 → 0,795 |

Le bootstrap apparié des AUROC ne montre aucune perte : aucun des 28 intervalles B − A
n'est entièrement sous 0. Le coreset garde les patchs les plus différents les uns des
autres. Ceux qu'on retire sont surtout des quasi-doublons.

### Le seuil de screw devient instable

Le coût moyen ne change pas, mais sur screw le seuil a basculé d'une stratégie à
l'autre :

| screw, `test_unseen` | Défauts manqués | Fausses alarmes | Coût |
|---|---|---|---|
| Coreset 10 % | 3,4 % | 18,8 % | 0,203 |
| Coreset 5 % | 26,3 % | 0,0 % | 0,132 |

Sur screw, les scores des vis saines et défectueuses se chevauchent. Deux stratégies
coûtent presque la même chose : un seuil bas (attraper les défauts, accepter quelques
fausses alarmes) ou un seuil haut (aucune fausse alarme, laisser passer les défauts
discrets).

Pour savoir si ce saut vient de la banque ou de la petite taille de la validation,
`threshold_stability.py` garde le modèle fixe et rejoue le choix du seuil sur
1 000 validations tirées au hasard :

| Catégorie | Coreset | Seuils p5–p95 | Tirages qui choisissent « zéro fausse alarme » |
|---|---|---|---|
| carpet | 10 % / 5 % | 1,20–1,26 / 1,20–1,47 | 3 % / 5 % |
| hazelnut | 10 % / 5 % | 2,33–2,46 / 2,33–2,46 | 53 % / 55 % |
| screw | 10 % / 5 % | 1,42–1,55 / 1,52–1,60 | **0,5 % / 44 %** |

- **Avec la banque à 10 %, le seuil de screw est stable** : il choisit presque toujours
  la même stratégie. **Avec la banque à 5 %, c'est pile ou face.** La banque plus petite
  a mis les deux stratégies à égalité, et la petite validation (80 vis saines,
  119 défectueuses) suffit ensuite à faire pencher d'un côté ou de l'autre.
- **Sur hazelnut**, l'hésitation existe avec les deux banques : là, c'est la validation
  seule qui joue, mais les seuils restent proches (2,33 à 2,46).

**Choix retenu : le coreset à 5 % pour les trois catégories.** Sous l'hypothèse de coût
choisie, screw fait même mieux sur le test (0,132 contre 0,203). La banque plus petite
n'a pas dégradé le tri : elle a révélé la fragilité de la règle de choix du seuil, qui
hésite entre deux stratégies presque équivalentes. Ni 5 % ni 10 % ne corrigent cette
règle. Pour une vraie usine, 26 % de vis défectueuses non signalées peut être
inacceptable : il faudrait alors fixer une contrainte explicite sur les défauts manqués
(voir les limites).

Détails : `reports/latency_*.csv`, `reports/bootstrap_diff_v3-localisation-8n_vs_v4-coreset-0.05.csv`,
`reports/threshold_stability.csv`.

## Déploiement : API, Docker et démo

![Page de démo : noisette défectueuse, carte de chaleur et superposition](reports/figures/demo_hazelnut.jpg)

*Page de démo servie par le conteneur Docker (v0.2.0). La noisette est jugée
défectueuse (score 3,339 pour un seuil de 2,424) et la zone la plus chaude de la carte
tombe sur le trou. Toutes les images de défaut ont servi à déterminer le seuil de production : la
figure montre le fonctionnement, pas une performance.*

**Le modèle de production.** Les 14 folds servent à mesurer. Pour servir, une banque
par catégorie est construite avec davantage de données (`splits/<catégorie>/production.json`) :
80 % de `train/good` et 60 % de `test/good` dans la banque, réduite à 5 % par le
coreset ; 20 % de `train/good`, 40 % de `test/good` et toutes les images de défaut pour
déterminer le seuil, avec la même règle de coût (p = 1 %, rapport 50).

| Catégorie | Seuil | FNR | FPR | FPR sur les pièces de `test/good` |
|---|---|---|---|---|
| carpet | 1,268 | 0,056 | 0,015 | 0,091 (1 sur 11) |
| hazelnut | 2,424 | 0,014 | 0,000 | 0,000 (0 sur 16) |
| screw | 1,588 | 0,227 | 0,000 | 0,000 (0 sur 16) |

Deux constructions successives à partir du même commit donnent exactement les mêmes
seuils : la construction est reproductible.

Ces taux sont mesurés sur les images qui ont servi à déterminer le seuil : ils sont
optimistes. Les estimations sur des défauts jamais vus sont celles des folds, plus
haut. Deux points à retenir :

- **carpet** : la seule fausse alarme sur les 67 tapis sans défaut de la validation
  tombe dans `test/good` : 1 sur 11 (9,1 %), contre 0 sur 56 dans `train/good`. Les
  images de `test/good` ont été prises dans les conditions des pièces défectueuses :
  ce sont les plus proches de la production. Sur une seule pièce, ce taux est très
  incertain (intervalle à 95 % d'environ 2 % à 38 %), mais il montre où se trouvent
  les difficultés.
- **screw** : 27 des 119 vis défectueuses restent sous le seuil (19 avec la banque à
  10 % de la v0.1.0). Leurs scores sont mêlés à ceux des vis sans défaut : pour les
  rattraper, il faudrait baisser le seuil, et des vis normales se mettraient à sonner.
  Comme les pièces sans défaut sont bien plus nombreuses (k ≈ 0,5), chaque fausse
  alarme ajoutée pèse ici autant que trois vis rattrapées, et la règle garde le seuil
  haut. Ce seuil est instable (section V4). Avec des défauts plus fréquents, ou
  un défaut manqué plus coûteux, le seuil descendrait : le bon seuil dépend du modèle,
  mais aussi de l'usine.

**L'API.**

| Route | Rôle |
|---|---|
| `GET /` | page de démo |
| `GET /health` | état du service et catégories chargées |
| `POST /predict` | formulaire `file` + `category` : score, seuil, décision et carte de chaleur en PNG (base64) ; 422 si la catégorie est inconnue, 400 si le fichier n'est pas une image lisible |
| `GET /docs` | documentation interactive générée par FastAPI |

**Lancer l'API avec Docker.** Les artefacts (banques et `config.json`, environ
52 Mo) ne sont pas dans git. Ils sont publiés dans la
[release v0.2.0](https://github.com/raybelpro77git/mvtec-anomaly-qc/releases/tag/v0.2.0),
avec leur empreinte SHA-256 :

```bash
gh release download v0.2.0 --pattern "artifacts-v0.2.0.tar.gz*"
sha256sum -c artifacts-v0.2.0.tar.gz.sha256   # vérifie le téléchargement
tar -xzf artifacts-v0.2.0.tar.gz              # crée artifacts/
```

Les artefacts de la V3 (coreset 10 %) restent disponibles dans la
[release v0.1.0](https://github.com/raybelpro77git/mvtec-anomaly-qc/releases/tag/v0.1.0).

On peut aussi les reconstruire à partir de MVTec AD avec
`uv run python scripts/build_artifacts.py`. Les banques sont dérivées des images de
MVTec AD : elles suivent la même licence (CC BY-NC-SA 4.0, usage non commercial).
Une fois `artifacts/` en place :

```bash
docker build -t mvtec-anomaly-qc:0.2.0 .
docker run --rm -p 8000:8000 mvtec-anomaly-qc:0.2.0
```

Puis ouvrir `http://127.0.0.1:8000/`, ou appeler l'API directement :

```bash
curl -F "file=@data/mvtec_ad/screw/test/thread_side/000.png" -F "category=screw" \
  http://127.0.0.1:8000/predict
```

Sans Docker : `uv run uvicorn anomaly_qc.deployment.serve:app --port 8000`. Trois
variables d'environnement règlent le service : `ARTIFACTS_DIR` (par défaut
`artifacts`), `CATEGORIES` (par défaut `carpet,hazelnut,screw`) et `DEVICE` (par
défaut `cuda` si disponible, sinon `cpu`).

**Choix notables.**

- **Image PyTorch CPU** (640 Mo compressée, 2,71 Go sur disque) : elle tourne sur
  n'importe quelle machine, sans carte NVIDIA. Les banques n'en représentent que 4 % ;
  le reste est surtout PyTorch. Les scores diffèrent du GPU d'environ 5 × 10⁻⁵ (1,59460 contre
  1,59464 sur `screw/thread_side/000`), sans changer la décision.
- **Même PyTorch qu'en évaluation** : `torch==2.11.0` est épinglé dans les deux extras
  (`cpu` pour Docker et la CI, `cu128` en développement).
- **Démarrage sans internet** : les poids ResNet-18 sont téléchargés pendant la
  construction de l'image.
- **Les images MVTec n'entrent jamais dans l'image** : le `.dockerignore` est une liste
  blanche.
- **Modèle chargé une seule fois**, au démarrage ; un artefact manquant empêche le
  service de démarrer. Docker vérifie `/health` toutes les 30 s.
- **Pas d'administrateur** : le serveur ne tourne pas en `root`, l'administrateur du
  système, mais avec un utilisateur ordinaire. Si une faille était trouvée dans l'API,
  elle ne donnerait pas tous les droits dans le conteneur.

## Limites connues

Résumé ci-dessous ; la fiche complète est dans [`MODEL_CARD.md`](MODEL_CARD.md).

- **Fils sombres et peu contrastés sur carpet** : 4 fils sur 19 non signalés
  (AUPRO@0,05 de 0,438 sur `carpet/thread`).
- **Sensibilité à un coin de l'image sur carpet** : les tapis sans défaut les plus
  suspects ont leur pic au même coin, en bas à gauche. Sur 4 d'entre eux, rien n'est
  visible à cet endroit. Leurs scores recouvrent ceux des fils manqués. Causes
  possibles, pas encore départagées : un écart de prise de vue dans ce coin (mise au
  point, éclairage), et le remplissage par des zéros du lissage 3 × 3, qui rend les
  bords plus sensibles. Une ablation est prévue pour trancher.
- **Petits ensembles de test** : un FPR de 0,091 correspond à 1 pièce sur 11. Les taux
  du seuil n'ont pas encore d'intervalle de confiance.
- **Coûts et prévalence supposés**, pas mesurés en usine.
- **Seuils de production mesurés sur leur propre validation** : leurs taux d'erreur
  sont optimistes, et sur screw, 23 % des vis défectueuses de cette validation restent
  déjà sous le seuil.
- **Seuil de screw instable** avec le coreset à 5 % : sur 1 000 validations tirées au
  hasard, 44 % choisissent la stratégie « zéro fausse alarme » et 56 % l'autre. Sur le
  test, 26 % des vis défectueuses passent. Une règle plus robuste (contrainte sur les
  défauts manqués, ou médiane des seuils du bootstrap) reste à évaluer.
- **Banque construite avec 40 % de `test/good`**, écart assumé à l'article PatchCore
  (nécessaire pour corriger le raccourci de provenance).

## Reproduire les résultats

Prérequis : Python 3.12, [uv](https://docs.astral.sh/uv/), un GPU NVIDIA conseillé.

```bash
git clone https://github.com/raybelpro77git/mvtec-anomaly-qc.git
cd mvtec-anomaly-qc
uv sync --extra cu128   # PyTorch CUDA 12.8 ; --extra cpu sans GPU NVIDIA
```

PyTorch est installé par un extra : un simple `uv sync`, sans `--extra`, le
désinstalle.

Télécharger MVTec AD depuis le [site de MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad)
et placer les catégories dans `data/mvtec_ad/` (`data/mvtec_ad/carpet/`, etc.).

Les splits de `splits/` sont déjà versionnés. Pour les régénérer :
`uv run python scripts/make_splits.py`.

```bash
# V1 : classifieur supervisé (14 folds × 3 seeds), puis intervalles de confiance
uv run python scripts/train_v1.py
uv run python scripts/bootstrap_v1.py --experiment v1-classifier

# V2 : PatchCore, puis comparaison appariée avec la V1
uv run python scripts/train_v2.py
uv run python scripts/bootstrap_v1.py --experiment v2-patchcore
uv run python scripts/compare_versions.py

# V3 : localisation, seuil au coût, figures
uv run python scripts/evaluate_v3.py
uv run python scripts/threshold_v3.py
uv run python scripts/plot_heatmaps.py --category hazelnut --held-out crack --n-rows 4 --dpi 100 --format jpg

# V4 : coreset à 5 %, comparaison, seuil, stabilité, artefacts de production, latence
uv run python scripts/evaluate_v3.py --coreset-ratio 0.05 --experiment v4-coreset-0.05
uv run python scripts/compare_versions.py --experiment-a v3-localisation-8n --experiment-b v4-coreset-0.05
uv run python scripts/threshold_v3.py --coreset-ratio 0.05 --predictions-experiment v4-coreset-0.05 \
  --experiment v4-threshold-coreset-0.05 --out reports/threshold_v4-coreset-0.05.csv
uv run python scripts/threshold_stability.py
uv run python scripts/build_artifacts.py
uv run python scripts/benchmark_latency.py --output reports/latency_coreset5.csv
```

Les mesures de latence dépendent de la machine : elles ne se comparent qu'à matériel
et nombre de threads identiques.

Les runs sont enregistrés dans `mlflow.db` ; pour les parcourir :
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Tests et qualité : `uv run pytest` (197 tests), `uv run ruff check .`, exécutés aussi
par la CI GitHub Actions (PyTorch CPU) sur `main` et sur chaque pull request.

## Organisation du dépôt

| Élément | Rôle |
|---|---|
| `src/anomaly_qc/data/` | inventaire, splits, dataset, transformations, masques |
| `src/anomaly_qc/models/` | classifieur V1, PatchCore (extracteur, banque, coreset, cartes) |
| `src/anomaly_qc/training/` | entraînement V1, pipeline PatchCore partagé V2 / V3 |
| `src/anomaly_qc/evaluation/` | bootstrap, métriques de localisation, seuil au coût et sa stabilité, mesure de latence |
| `src/anomaly_qc/tracking.py` | traçabilité MLflow (commit, état du dépôt, empreintes) |
| `src/anomaly_qc/visualization.py` | figures des cartes de chaleur |
| `src/anomaly_qc/deployment/` | artefacts, détecteur, rendu de la carte, API FastAPI, réglages, point d'entrée Uvicorn, page de démo |
| `Dockerfile`, `.dockerignore` | image de l'API (PyTorch CPU, artefacts et poids inclus) |
| `scripts/` | points d'entrée minces, un par étape (dont le benchmark de latence et la stabilité du seuil) |
| `splits/` | les 14 folds en JSON et le découpage de production par catégorie |
| `reports/` | résultats chiffrés (CSV) et figures citées ici |
| `tests/` | tests unitaires (pytest) |

## Licence et attribution

Les images de MVTec AD, les figures qui en sont dérivées (`reports/figures/`) et les
banques de mémoire publiées dans la release sont sous licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) :
usage non commercial uniquement.

> Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, Carsten Steger.
> *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for
> Unsupervised Anomaly Detection.* International Journal of Computer Vision, 2021.

PatchCore : Karsten Roth et al., *Towards Total Recall in Industrial Anomaly
Detection*, CVPR 2022.
