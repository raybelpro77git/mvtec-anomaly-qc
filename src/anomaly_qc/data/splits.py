import random
from pathlib import Path

from anomaly_qc.data.inventory import list_images


def split_files(
    files: list[str], val_frac: float, test_frac: float, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Mélange les fichiers et les répartit en (train, val, test)."""
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac > 1:
        raise ValueError(
            f"Proportions invalides : val_frac={val_frac} et test_frac={test_frac} "
            "doivent être positifs ou nuls et leur somme ne doit pas dépasser 1."
        )

    shuffled = sorted(files)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_val = round(len(shuffled) * val_frac)
    n_test = round(len(shuffled) * test_frac)

    val = sorted(shuffled[:n_val])
    test = sorted(shuffled[n_val : n_val + n_test])
    train = sorted(shuffled[n_val + n_test :])

    return train, val, test


def _rel_paths(folder: Path, root: Path) -> list[str]:
    """Renvoie les chemins relatifs POSIX des images d'un dossier."""
    return [img.relative_to(root).as_posix() for img in list_images(folder)]


def assign_roles(root: Path, category: str, seed: int) -> dict:
    """Attribue un rôle fixe à chaque image d'une catégorie."""
    category_dir = root / category
    if not category_dir.is_dir():
        raise ValueError(
            f"Catégorie introuvable ou invalide '{category}' : dossier attendu {category_dir}"
        )

    train_good_files = _rel_paths(category_dir / "train" / "good", root)
    train_normal, val_normal, _ = split_files(
        train_good_files, val_frac=0.2, test_frac=0.0, seed=seed
    )

    test_good = _rel_paths(category_dir / "test" / "good", root)

    defects: dict[str, dict[str, list[str]]] = {}
    test_dir = category_dir / "test"
    defect_dirs = sorted(
        d for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
    )
    for defect_dir in defect_dirs:
        defect_files = _rel_paths(defect_dir, root)
        d_train, d_val, d_test = split_files(
            defect_files, val_frac=0.2, test_frac=0.2, seed=seed
        )
        defects[defect_dir.name] = {
            "train": d_train,
            "val": d_val,
            "test": d_test,
        }

    return {
        "train_normal": train_normal,
        "val_normal": val_normal,
        "test_good": test_good,
        "defects": defects,
    }

def build_fold(roles: dict, held_out: str) -> dict[str, list[str]]:
    """Construit les 6 ensembles d'un fold à partir des rôles d'une catégorie."""
    defects = roles["defects"]
    if held_out not in defects:
        available = ", ".join(sorted(defects))
        raise ValueError(
            f"Type de défaut inconnu '{held_out}'. Types disponibles : {available}"
        )

    train_defect: list[str] = []
    val_defect: list[str] = []
    test_seen: list[str] = list(roles["test_good"])

    for defect_type, splits in defects.items():
        if defect_type == held_out:
            continue
        train_defect.extend(splits["train"])
        val_defect.extend(splits["val"])
        test_seen.extend(splits["test"])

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