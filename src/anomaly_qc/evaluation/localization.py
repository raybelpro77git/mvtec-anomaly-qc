"""Métriques de localisation : comparer les cartes de chaleur aux masques.

Chaque pixel des images de test devient un exemple : les pixels des masques
marquent les défauts, et la carte de chaleur donne le score de chaque pixel.
"""

import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def pixel_auroc(maps: torch.Tensor, masks: torch.Tensor) -> float:
    """Calcule l'AUROC au pixel sur un ensemble d'images de test.

    Tous les pixels de toutes les images sont mélangés : un grand défaut, qui
    a beaucoup de pixels, pèse donc plus qu'un petit. L'AUPRO corrige ce
    déséquilibre en donnant le même poids à chaque défaut.

    Args:
        maps: Cartes de chaleur de forme ``(N, H, W)``.
        masks: Masques booléens de même forme, True sur les pixels de défaut.

    Returns:
        L'AUROC au pixel, entre 0 et 1.

    Raises:
        ValueError: Si les formes diffèrent, ou s'il manque des pixels de
            défaut ou des pixels normaux.
    """

    if maps.shape != masks.shape:
        raise ValueError(
            f"Formes incompatibles : cartes {tuple(maps.shape)}, "
            f"masques {tuple(masks.shape)}."
        )

    flat_maps = maps.flatten().cpu().numpy()
    flat_masks = masks.flatten().cpu().numpy()

    if flat_masks.all() or not flat_masks.any():
        raise ValueError("Il faut au moins un pixel de défaut et un pixel normal.")

    return float(roc_auc_score(flat_masks, flat_maps))


def defect_regions(masks: torch.Tensor) -> list[np.ndarray]:
    """Sépare les défauts des masques : une entrée par zone de défaut connexe.

    Une image peut contenir plusieurs défauts séparés : chacun devient une
    entrée à part, pour que l'AUPRO lui donne le même poids qu'aux autres.
    Deux pixels sont reliés s'ils se touchent par un côté, pas par un coin.

    Args:
        masks: Masques booléens de forme ``(N, H, W)``.

    Returns:
        Pour chaque défaut, les positions de ses pixels dans les masques
        aplatis par ``flatten()``, toutes images confondues.
    """

    masks_np = masks.cpu().numpy()
    _, h, w = masks_np.shape

    regions: list[np.ndarray] = []

    for i, mask in enumerate(masks_np):
        labeled, n = ndimage.label(mask)
        offset = i * h * w

        for numero in range(1, n + 1):
            indices = np.flatnonzero(labeled == numero)
            regions.append(indices + offset)

    return regions
