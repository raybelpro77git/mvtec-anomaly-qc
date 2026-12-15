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
        category_dir = root / category
        if not category_dir.is_dir():
            raise ValueError(
                f"Catégorie introuvable ou invalide '{category}' : dossier attendu {category_dir}"
            )

        good_gt_dir = category_dir / "ground_truth" / "good"
        if good_gt_dir.exists():
            raise ValueError(
                f"Arborescence corrompue pour '{category}' : {good_gt_dir} ne devrait pas exister"
            )

        total_images = 0
        for split in SPLITS:
            split_dir = category_dir / split
            if not split_dir.is_dir():
                raise ValueError(
                    f"Split manquant pour '{category}' : dossier attendu {split_dir}"
                )

            defect_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
            for defect_dir in defect_dirs:
                defect_type = defect_dir.name
                images = list_images(defect_dir)
                total_images += len(images)
                n_masks = (
                    0
                    if defect_type == "good"
                    else count_masks(category_dir, defect_type, images)
                )
                rows.append(
                    {
                        "category": category,
                        "split": split,
                        "defect_type": defect_type,
                        "n_images": len(images),
                        "n_masks": n_masks,
                        "resolutions": describe_resolutions(images),
                    }
                )

        if total_images == 0:
            raise ValueError(
                f"Aucune image trouvée pour la catégorie '{category}' dans {category_dir}"
            )

    return pd.DataFrame(rows)
