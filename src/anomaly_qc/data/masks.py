"""Masques de défauts de MVTec AD.

Chaque image de défaut a un masque, rangé dans ground_truth/ : ses pixels
blancs marquent le défaut. Une image normale n'en a pas, et son masque est
entièrement noir.
"""

from pathlib import PurePosixPath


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
