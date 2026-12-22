"""Masques de défauts de MVTec AD.

Chaque image de défaut a un masque, rangé dans ground_truth/ : ses pixels
blancs marquent le défaut. Une image normale n'en a pas, et son masque est
entièrement noir.
"""

from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image


def mask_path_for(rel_path: str) -> str | None:
    """Renvoie le chemin du masque d'une image, ou None pour une normale.

    Par exemple, ``carpet/test/color/000.png`` donne
    ``carpet/ground_truth/color/000_mask.png``. Seuls les chemins sont
    manipulés : la fonction ne lit aucun fichier.

    Args:
        rel_path: Chemin d'une image, relatif à data/mvtec_ad.

    Returns:
        Le chemin du masque, relatif à data/mvtec_ad, ou None si l'image est
        normale.

    Raises:
        ValueError: Si une image de défaut n'est pas rangée dans
            ``<catégorie>/test/<type de défaut>/``.
    """

    if "/good/" in rel_path:
        return None

    parts = PurePosixPath(rel_path).parts

    if len(parts) != 4 or parts[1] != "test":
        raise ValueError(
            f"Chemin d'image de défaut invalide : '{rel_path}'. "
            "Format attendu : '<category>/test/<defect_type>/<filename>'."
        )

    category, _, defect_type, filename = parts
    stem = PurePosixPath(filename).stem
    return str(PurePosixPath(category, "ground_truth", defect_type, f"{stem}_mask.png"))


def load_mask(root: str | Path, rel_path: str, size: int = 224) -> torch.Tensor:
    """Charge le masque d'une image à la taille des images du modèle.

    Le masque est redimensionné au plus proche voisin : il garde ainsi
    seulement les valeurs 0 et 255, sans les gris qu'un redimensionnement
    bilinéaire créerait au bord des défauts. Comme les images, il est étiré
    en carré sans recadrage, et reste donc aligné avec elles.

    Args:
        root: Racine du dataset, à laquelle les chemins sont relatifs.
        rel_path: Chemin de l'image, relatif à ``root``.
        size: Côté du masque carré en sortie, en pixels.

    Returns:
        Tenseur booléen de forme ``(size, size)`` : True sur les pixels de
        défaut. Entièrement False pour une image normale.

    Raises:
        FileNotFoundError: Si le masque d'une image de défaut est absent.
    """
    mask_rel = mask_path_for(rel_path=rel_path)

    if mask_rel is None:
        return torch.zeros((size, size), dtype=torch.bool)

    with Image.open(Path(root) / mask_rel) as img:
        mask = img.convert("L")
        mask = mask.resize((size, size), Image.NEAREST)

    return torch.from_numpy(np.array(mask) > 127)


def load_masks(
    root: str | Path, samples: list[tuple[str, int]], size: int = 224
) -> torch.Tensor:
    """Charge les masques de plusieurs images, dans l'ordre de ``samples``.

    L'ordre est celui du loader d'évaluation : le i-ème masque correspond
    à la i-ème carte de chaleur. Une image de défaut dont le masque est vide
    est refusée : elle ne compterait dans aucune région de l'AUPRO, et
    disparaîtrait des métriques sans aucun message.

    Args:
        root: Racine du dataset, à laquelle les chemins sont relatifs.
        samples: Couples (chemin, étiquette), par exemple ceux renvoyés par
            ``make_eval_loader``.
        size: Côté des masques carrés en sortie, en pixels.

    Returns:
        Tenseur booléen de forme ``(N, size, size)``.

    Raises:
        ValueError: Si ``samples`` est vide, ou si une image de défaut a un
            masque vide.
        FileNotFoundError: Si le masque d'une image de défaut est absent.
    """
    if not samples:
        raise ValueError(
            "Liste d'échantillons vide, impossible de charger les masques."
        )

    list_masks: list[torch.Tensor] = []

    for path, label in samples:
        mask = load_mask(root, path, size)

        if label == 1 and not mask.any():
            raise ValueError(f"Masque vide pour une image de défaut : {path}")

        list_masks.append(mask)

    return torch.stack(list_masks)
