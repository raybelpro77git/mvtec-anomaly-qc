"""Découpage reproductible de MVTec AD en folds "leave-one-defect-type-out".

Pour chaque catégorie, chaque image reçoit un rôle fixe une seule fois
(assign_roles), puis chaque fold est assemblé en retirant un type de défaut
de l'entraînement et de la validation (build_fold). Les folds sont écrits en
JSON dans splits/<catégorie>/fold_<type>.json et versionnés dans git, pour que
V1, V2 et V3 soient toujours évaluées sur exactement les mêmes images.

build_production_split regroupe les mêmes rôles en un découpage unique pour
le déploiement, sans type tenu à l'écart (splits/<catégorie>/production.json).
"""

import json
import random
from pathlib import Path

from anomaly_qc.data.inventory import list_images


def _write_json(path: Path, content: dict) -> None:
    """Écrit un dictionnaire en JSON, avec un formatage stable pour git.

    Args:
        path: Chemin du fichier à écrire (écrasé s'il existe).
        content: Le dictionnaire à écrire.
    """
    with open(path, "w", encoding="utf-8") as f:
        # indent=2 : une image par ligne, pour des diffs git précis.
        json.dump(content, f, indent=2, ensure_ascii=False)
        # Saut de ligne final : convention POSIX, sans lequel git affiche
        # « No newline at end of file ».
        f.write("\n")


def split_files(
    files: list[str], val_frac: float, test_frac: float, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Mélange les fichiers et les répartit en (train, val, test).

    Args:
        files: Chemins des fichiers à répartir.
        val_frac: Proportion destinée à la validation, entre 0 et 1.
        test_frac: Proportion destinée au test, entre 0 et 1.
        seed: Graine du tirage aléatoire.

    Returns:
        Le tuple (train, val, test), chaque liste triée. Le train reçoit
        tout ce qui n'est ni en validation ni en test.

    Raises:
        ValueError: Si une proportion est négative ou si leur somme dépasse 1.
    """
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac > 1:
        raise ValueError(
            f"Proportions invalides : val_frac={val_frac} et test_frac={test_frac} "
            "doivent être positifs ou nuls et leur somme ne doit pas dépasser 1."
        )

    # Le mélange dépend de l'ordre de départ : on trie d'abord pour obtenir
    # le même résultat quel que soit l'ordre reçu. sorted() crée aussi une
    # copie, donc la liste de l'appelant n'est pas modifiée par shuffle.
    shuffled = sorted(files)
    # Générateur local plutôt que random.seed() : le hasard du reste du
    # programme ne peut ni perturber ce tirage, ni être perturbé par lui.
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_val = round(len(shuffled) * val_frac)
    n_test = round(len(shuffled) * test_frac)

    # Chaque partie est renvoyée triée pour un JSON stable et des diffs git
    # lisibles.
    val = sorted(shuffled[:n_val])
    test = sorted(shuffled[n_val : n_val + n_test])
    train = sorted(shuffled[n_val + n_test :])

    return train, val, test


def _rel_paths(folder: Path, root: Path) -> list[str]:
    """Renvoie les chemins relatifs POSIX des images d'un dossier.

    Args:
        folder: Dossier contenant les images.
        root: Racine du dataset, à partir de laquelle les chemins sont exprimés.

    Returns:
        Les chemins relatifs à root, triés, par exemple "carpet/test/cut/003.png".
    """
    # Chemins relatifs et séparateurs "/" : le JSON doit fonctionner sur toute
    # machine (CI, autre poste, Windows), pas seulement sur celle qui l'a écrit.
    return [img.relative_to(root).as_posix() for img in list_images(folder)]


def assign_roles(root: Path, category: str, seed: int) -> dict:
    """Attribue un rôle fixe à chaque image d'une catégorie.

    Chaque dossier est découpé séparément :
        - train/good en 80 / 20 (entraînement, validation), jamais au test ;
        - test/good en 40 / 20 / 40 (entraînement, validation, test) ;
        - chaque type de défaut en 60 / 20 / 20 (entraînement, validation, test).

    Pourquoi test/good va aussi à l'entraînement et en validation : les
    images de test/ sont prises dans d'autres conditions que celles de
    train/. Avec des normales venues seulement de train/ et des défauts venus
    de test/, le classifieur de la V1 a appris à reconnaître le dossier, pas
    le défaut (mesuré le 18/12/2026 : validation 1,00, test_seen 0,59). Le
    test, lui, ne garde que des normales de test/ : normales et défauts y
    sont pris dans les mêmes conditions, et le dossier n'y aide pas.

    Ces rôles ne dépendent pas du fold : build_fold les assemble ensuite
    selon le type retiré.

    Args:
        root: Racine du dataset MVTec AD.
        category: Nom de la catégorie, par exemple "carpet".
        seed: Graine du tirage aléatoire.

    Returns:
        Un dictionnaire avec les clés "train_normal", "val_normal",
        "test_good" (listes triées de chemins) et "defects", qui associe à
        chaque type de défaut un dictionnaire {"train", "val", "test"}.

    Raises:
        ValueError: Si le dossier de la catégorie n'existe pas.
    """
    category_dir = root / category
    # Erreur explicite plutôt que le FileNotFoundError technique que lèverait
    # iterdir() plus bas sur une faute de frappe.
    if not category_dir.is_dir():
        raise ValueError(
            f"Catégorie introuvable ou invalide '{category}' : dossier attendu {category_dir}"
        )

    # train/good : entraînement et validation seulement. Ses images sont
    # prises dans d'autres conditions que les défauts : au test, elles
    # rendraient le dossier exploitable pour deviner l'étiquette.
    train_good_files = _rel_paths(category_dir / "train" / "good", root)
    train_good_train, train_good_val, _ = split_files(
        train_good_files, val_frac=0.2, test_frac=0.0, seed=seed
    )

    # test/good : 40 % pour que le dossier ne prédise plus l'étiquette à
    # l'entraînement, 20 % pour que la validation puisse révéler un raccourci,
    # 40 % pour garder assez de normales au test.
    test_good_files = _rel_paths(category_dir / "test" / "good", root)
    test_good_train, test_good_val, test_good_test = split_files(
        test_good_files, val_frac=0.2, test_frac=0.4, seed=seed
    )

    defects: dict[str, dict[str, list[str]]] = {}
    test_dir = category_dir / "test"
    # Tri des dossiers : iterdir() ne garantit aucun ordre.
    defect_dirs = sorted(
        d for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
    )
    for defect_dir in defect_dirs:
        defect_files = _rel_paths(defect_dir, root)
        # Chaque type est découpé séparément, pour que chacun soit représenté
        # en entraînement, en validation et en test.
        d_train, d_val, d_test = split_files(
            defect_files, val_frac=0.2, test_frac=0.2, seed=seed
        )
        defects[defect_dir.name] = {
            "train": d_train,
            "val": d_val,
            "test": d_test,
        }

    # Le découpage du normal ne dépend pas du fold : la V2, qui n'apprend que
    # sur des normales, peut n'être entraînée qu'une fois par catégorie.
    # + crée une nouvelle liste ; extend() modifierait la première sur place
    # et renverrait None.
    return {
        "train_normal": sorted(train_good_train + test_good_train),
        "val_normal": sorted(train_good_val + test_good_val),
        "test_good": test_good_test,
        "defects": defects,
    }


def build_fold(roles: dict, held_out: str) -> dict[str, list[str]]:
    """Construit les 6 ensembles d'un fold à partir des rôles d'une catégorie.

    Le type held_out est exclu de l'entraînement et de la validation : toutes
    ses images vont dans test_unseen, pour mesurer la détection d'un défaut
    jamais vu.

    Args:
        roles: Les rôles renvoyés par assign_roles.
        held_out: Le type de défaut à retirer, par exemple "cut".

    Returns:
        Un dictionnaire avec les clés "train_normal", "val_normal",
        "train_defect", "val_defect", "test_seen" et "test_unseen", chacune
        associée à une liste triée de chemins.

    Raises:
        ValueError: Si held_out n'est pas un type de défaut de la catégorie.
    """
    defects = roles["defects"]
    # Sans cette vérification, une faute de frappe produirait un fold sans
    # aucun défaut inconnu, sans le signaler.
    if held_out not in defects:
        available = ", ".join(sorted(defects))
        raise ValueError(
            f"Type de défaut inconnu '{held_out}'. Types disponibles : {available}"
        )

    train_defect: list[str] = []
    val_defect: list[str] = []
    # Copie de test_good : extend() modifierait sinon la liste partagée par
    # tous les folds de la catégorie.
    test_seen: list[str] = list(roles["test_good"])

    for defect_type, splits in defects.items():
        if defect_type == held_out:
            continue
        train_defect.extend(splits["train"])
        val_defect.extend(splits["val"])
        test_seen.extend(splits["test"])

    # Le type retiré n'apparaît qu'ici, avec toutes ses images : il ne doit
    # influencer ni l'entraînement ni la validation, même indirectement.
    held_out_splits = defects[held_out]
    test_unseen = (
        list(roles["test_good"])
        + held_out_splits["train"]
        + held_out_splits["val"]
        + held_out_splits["test"]
    )

    return {
        "train_normal": sorted(roles["train_normal"]),
        "val_normal": sorted(roles["val_normal"]),
        "train_defect": sorted(train_defect),
        "val_defect": sorted(val_defect),
        "test_seen": sorted(test_seen),
        "test_unseen": sorted(test_unseen),
    }


def write_category_splits(
    root: Path, category: str, out_dir: Path, seed: int
) -> list[Path]:
    """Écrit un fichier JSON par fold pour une catégorie et renvoie leurs chemins.

    Args:
        root: Racine du dataset MVTec AD.
        category: Nom de la catégorie, par exemple "carpet".
        out_dir: Dossier de sortie ; les fichiers vont dans out_dir/<catégorie>/.
        seed: Graine du tirage aléatoire, enregistrée dans chaque fichier.

    Returns:
        Les chemins des fichiers écrits, un par type de défaut.

    Raises:
        ValueError: Si la catégorie n'existe pas (propagée depuis assign_roles).
    """
    # Rôles attribués une seule fois : une image garde le même rôle dans
    # tous les folds où son type est vu.
    roles = assign_roles(root, category, seed)

    category_out_dir = out_dir / category
    category_out_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    for held_out in sorted(roles["defects"]):
        fold = build_fold(roles, held_out)
        # Les métadonnées en tête rendent chaque fichier autodescriptif.
        content = {
            "category": category,
            "held_out": held_out,
            "seed": seed,
            **fold,
        }
        path = category_out_dir / f"fold_{held_out}.json"
        _write_json(path, content)
        written_paths.append(path)

    return written_paths


def build_production_split(roles: dict) -> dict[str, list[str]]:
    """Regroupe les rôles d'une catégorie en un découpage de production.

    En production, aucun type de défaut n'est tenu à l'écart. La banque
    prend 80 % de train/good et 60 % de test/good. Le seuil est déterminé
    sur des images que la banque n'a jamais vues : 20 % de train/good, les
    40 % restants de test/good et toutes les images de tous les défauts. Une
    pièce de la banque aurait un score proche de 0 et tirerait le seuil vers
    le bas ; trop peu de pièces sans défaut en validation rendraient chaque
    fausse alarme trop coûteuse (voir le commentaire plus bas).

    Les clés reprennent celles des folds (train_normal, val_normal,
    val_defect), pour réutiliser build_category_memory et score_validation
    sans les modifier. Il n'y a plus de test indépendant : les taux mesurés
    sur val_normal et val_defect sont optimistes, la performance attendue
    reste celle mesurée sur les folds de la V3.

    Args:
        roles: Les rôles renvoyés par assign_roles.

    Returns:
        Un dictionnaire avec les clés "train_normal", "val_normal" et
        "val_defect", chacune associée à une liste triée de chemins.

    Raises:
        ValueError: Si la catégorie n'a aucun type de défaut.
    """
    # Sans défaut, le seuil n'aurait rien à séparer : error_rates planterait
    # plus loin avec un message moins clair.
    if not roles["defects"]:
        raise ValueError("Aucun type de défaut : impossible de déterminer un seuil.")

    # Tous les types et toutes leurs parties : aucun défaut n'est tenu à
    # l'écart en production.
    all_defects = [
        path
        for splits in roles["defects"].values()
        for paths in splits.values()
        for path in paths
    ]

    # val_normal des rôles mélange 20 % de train/good et 20 % de test/good.
    # La part de train/good reste en validation : avec les 40 % de test/good
    # seuls, la validation n'aurait que 11 à 16 pièces sans défaut, et une
    # seule fausse alarme y pèserait autant qu'une quinzaine de défauts
    # manqués (mesuré le 24/12/2026 sur screw : FNR 17,6 %, FPR 0).
    val_from_train = [p for p in roles["val_normal"] if "/train/good/" in p]
    val_from_test = [p for p in roles["val_normal"] if "/test/good/" in p]

    return {
        "train_normal": sorted(roles["train_normal"] + val_from_test),
        "val_normal": sorted(val_from_train + roles["test_good"]),
        "val_defect": sorted(all_defects),
    }


def write_production_split(root: Path, category: str, out_dir: Path, seed: int) -> Path:
    """Écrit le découpage de production d'une catégorie et renvoie son chemin.

    La graine doit être celle des folds : assign_roles attribue alors les
    mêmes rôles. La banque de production contient les images train_normal
    des folds et la part de test/good de leur val_normal ; la validation du
    seuil contient la part de train/good de leur val_normal et leurs pièces
    sans défaut de test. La performance mesurée par la V3 reste ainsi
    valable pour le modèle déployé.

    Args:
        root: Racine du dataset MVTec AD.
        category: Nom de la catégorie, par exemple "carpet".
        out_dir: Dossier de sortie ; le fichier va dans
            out_dir/<catégorie>/production.json.
        seed: Graine du tirage aléatoire, enregistrée dans le fichier.

    Returns:
        Le chemin du fichier écrit.

    Raises:
        ValueError: Si la catégorie n'existe pas ou n'a aucun défaut
            (propagée depuis assign_roles et build_production_split).
    """
    roles = assign_roles(root, category, seed)
    split = build_production_split(roles)

    category_out_dir = out_dir / category
    category_out_dir.mkdir(parents=True, exist_ok=True)

    # Les métadonnées en tête permettent de reconnaître le fichier à sa lecture.
    content = {
        "category": category,
        "seed": seed,
        "split": "production",
        **split,
    }
    path = category_out_dir / "production.json"
    _write_json(path, content)

    return path
