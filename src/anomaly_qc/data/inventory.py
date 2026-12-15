"""Inventaire du dataset MVTec AD : compte et vérifie les images par catégorie.

Arborescence attendue pour chaque catégorie (convention MVTec AD) :

    <root>/<catégorie>/train/good/*.png
    <root>/<catégorie>/test/<type_de_défaut>/*.png   (dont test/good)
    <root>/<catégorie>/ground_truth/<type_de_défaut>/<nom>_mask.png

Les images "good" n'ont pas de masque : seuls les défauts sont annotés.
"""

from pathlib import Path

import pandas as pd
from PIL import Image

SPLITS = ("train", "test")


def list_images(folder: Path) -> list[Path]:
    """Renvoie les fichiers .png d'un dossier, triés par nom.

    Args:
        folder: Dossier à parcourir (non récursif).

    Returns:
        Chemins des fichiers .png, triés par ordre alphabétique. Liste vide si
        le dossier ne contient aucun .png.
    """
    # L'ordre de glob dépend du système de fichiers : on trie pour que les
    # découpages train/test construits à partir de cette liste soient
    # reproductibles d'une machine à l'autre.
    return sorted(folder.glob("*.png"))


def describe_resolutions(images: list[Path]) -> str:
    """Renvoie les résolutions distinctes, par exemple '1024x1024' ou '700x700, 900x900'.

    Args:
        images: Chemins des images à inspecter.

    Returns:
        Résolutions distinctes au format "LxH", triées et séparées par ", ".
        Chaîne vide si ``images`` est vide.
    """
    sizes = set()
    for path in images:
        # Image.open ne lit que l'en-tête : obtenir la taille ne décode pas les
        # pixels, ce qui garde l'inventaire rapide même sur tout le dataset.
        with Image.open(path) as img:
            sizes.add(img.size)
    # Tri pour une sortie déterministe : l'ordre d'itération d'un set ne l'est pas.
    return ", ".join(f"{w}x{h}" for w, h in sorted(sizes))


def count_masks(category_dir: Path, defect_type: str, images: list[Path]) -> int:
    """Vérifie que chaque image défectueuse a son masque et renvoie leur nombre.

    Lève ValueError si un masque manque.

    Args:
        category_dir: Dossier de la catégorie (par exemple ``<root>/carpet``).
        defect_type: Nom du type de défaut, identique dans ``test/`` et
            ``ground_truth/``.
        images: Images de ``test/<defect_type>`` dont on attend un masque.

    Returns:
        Le nombre de masques, égal au nombre d'images une fois la vérification
        passée.

    Raises:
        ValueError: Si au moins une image n'a pas de masque. Le message liste
            toutes les images concernées.
    """
    missing = []
    for image in images:
        # Convention MVTec AD : le masque de "000.png" s'appelle "000_mask.png".
        mask = category_dir / "ground_truth" / defect_type / f"{image.stem}_mask.png"
        if not mask.exists():
            missing.append(image.name)

    # On collecte tous les manquants avant de lever l'erreur, pour que le
    # message les liste en une fois au lieu de les révéler un par un.
    if missing:
        raise ValueError(
            f"Masques manquants pour {category_dir.name}/{defect_type} : {', '.join(missing)}"
        )

    return len(images)


def build_inventory(root: Path, categories: list[str]) -> pd.DataFrame:
    """Une ligne par (catégorie, split, type de défaut).

    Args:
        root: Dossier racine du dataset MVTec AD.
        categories: Noms des catégories à inventorier (par exemple
            ``["carpet", "screw"]``).

    Returns:
        DataFrame avec les colonnes ``category``, ``split``, ``defect_type``,
        ``n_images``, ``n_masks`` et ``resolutions``.

    Raises:
        ValueError: Si une catégorie n'existe pas, si un split ``train`` ou
            ``test`` manque, si un dossier ``ground_truth/good`` est présent,
            si une catégorie ne contient aucune image, ou si un masque manque
            (voir ``count_masks``).
    """
    rows = []
    for category in categories:
        category_dir = root / category
        # Erreur plutôt que silence : une faute de frappe dans le nom de
        # catégorie donnerait sinon un inventaire incomplet sans que rien ne
        # le signale.
        if not category_dir.is_dir():
            raise ValueError(
                f"Catégorie introuvable ou invalide '{category}' : dossier attendu {category_dir}"
            )

        # Les images "good" n'ont pas de masque dans MVTec AD : ce dossier
        # signale une arborescence modifiée ou mal extraite.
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

            # iterdir ne garantit aucun ordre : le tri rend les lignes de
            # l'inventaire stables d'une exécution à l'autre.
            defect_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
            for defect_dir in defect_dirs:
                defect_type = defect_dir.name
                images = list_images(defect_dir)
                total_images += len(images)
                # Les images "good" n'ont pas de masque : 0 attendu, rien à vérifier.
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

        # Des dossiers présents mais vides (extraction interrompue, par
        # exemple) passeraient tous les contrôles précédents.
        if total_images == 0:
            raise ValueError(
                f"Aucune image trouvée pour la catégorie '{category}' dans {category_dir}"
            )

    return pd.DataFrame(rows)
