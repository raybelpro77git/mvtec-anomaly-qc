"""Inventaire du dataset MVTec AD : compte et vérifie les images par catégorie."""

from pathlib import Path

import pandas as pd
from PIL import Image

SPLITS = ("train", "test")


def list_images(folder: Path) -> list[Path]:
    """Renvoie les fichiers .png d'un dossier, triés par nom."""
    return sorted(folder.glob("*.png"))


def describe_resolutions(images: list[Path]) -> str:
    """Renvoie les résolutions distinctes, par exemple '1024x1024' ou '700x700, 900x900'."""
    sizes = set()
    for path in images:
        with Image.open(path) as img:
            sizes.add(img.size)
    return ", ".join(f"{w}x{h}" for w, h in sorted(sizes))


def count_masks(category_dir: Path, defect_type: str, images: list[Path]) -> int:
    """Vérifie que chaque image défectueuse a son masque et renvoie leur nombre.

    Lève ValueError si un masque manque.
    """
    missing = []
    for image in images:
        mask = category_dir / "ground_truth" / defect_type / f"{image.stem}_mask.png"
        if not mask.exists():
            missing.append(image.name)

    if missing:
        raise ValueError(
            f"Masques manquants pour {category_dir.name}/{defect_type} : {', '.join(missing)}"
        )

    return len(images)


def build_inventory(root: Path, categories: list[str]) -> pd.DataFrame:
    """Une ligne par (catégorie, split, type de défaut)."""
    rows = []
    for category in categories:
        # 1. Vérifier que root / category existe, sinon ValueError.
        # 2. Vérifier que ground_truth/good n'existe pas, sinon ValueError.
        # 3. Pour chaque split, pour chaque sous-dossier (= type de défaut) :
        #    - lister les images ;
        #    - n_masks = 0 si "good", sinon count_masks(...) ;
        #    - ajouter un dict à rows.
        # 4. Si la catégorie n'a aucune image, ValueError.
        ...
    return pd.DataFrame(rows)