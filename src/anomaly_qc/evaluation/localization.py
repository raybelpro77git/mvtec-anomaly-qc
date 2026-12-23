"""Métriques de localisation : comparer les cartes de chaleur aux masques.

Chaque pixel des images de test devient un exemple : les pixels des masques
marquent les défauts, et la carte de chaleur donne le score de chaque pixel.
"""

import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def _check_shapes(maps: torch.Tensor, masks: torch.Tensor) -> None:
    """Lève une ValueError si les cartes et les masques n'ont pas la même forme."""
    if maps.shape != masks.shape:
        raise ValueError(
            f"Formes incompatibles : cartes {tuple(maps.shape)}, "
            f"masques {tuple(masks.shape)}."
        )


def _flatten_checked(
    maps: torch.Tensor, masks: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Vérifie les formes et les deux classes, puis aplatit cartes et masques."""

    _check_shapes(maps, masks)

    flat_maps = maps.flatten().cpu().numpy()
    flat_masks = masks.flatten().cpu().numpy()

    if flat_masks.all() or not flat_masks.any():
        raise ValueError("Il faut au moins un pixel de défaut et un pixel normal.")

    return flat_maps, flat_masks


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

    flat_maps, flat_masks = _flatten_checked(maps, masks)

    return float(roc_auc_score(flat_masks, flat_maps))


def defect_regions(masks: torch.Tensor) -> list[np.ndarray]:
    """Sépare les défauts des masques : une entrée par zone de défaut connexe.

    Une image peut contenir plusieurs défauts séparés : chacun devient une
    entrée à part, pour que l'AUPRO lui donne le même poids qu'aux autres.
    Deux pixels sont reliés s'ils se touchent par un côté ou par un coin
    (8 voisins), comme dans le code d'évaluation de MVTec : une fissure
    fine en diagonale reste un seul défaut.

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
        labeled, n = ndimage.label(mask, structure=np.ones((3, 3)))
        offset = i * h * w

        for numero in range(1, n + 1):
            indices = np.flatnonzero(labeled == numero)
            regions.append(indices + offset)

    return regions


def pro_curve(
    maps: torch.Tensor, masks: torch.Tensor, *, n_thresholds: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule la courbe PRO : couverture moyenne des défauts selon les fausses alarmes.

    Pour chaque seuil, de la valeur la plus haute des cartes à la plus basse,
    les pixels au-dessus du seuil sont allumés. On mesure alors la part des
    pixels normaux allumés (fausses alarmes), et la couverture de chaque
    défaut, moyennée sur les défauts : un petit défaut pèse autant qu'un grand.

    Args:
        maps: Cartes de chaleur de forme ``(N, H, W)``.
        masks: Masques booléens de même forme, True sur les pixels de défaut.
        n_thresholds: Nombre de seuils, régulièrement espacés.

    Returns:
        Les fausses alarmes et le PRO, un point par seuil, des seuils les
        plus stricts aux plus permissifs.

    Raises:
        ValueError: Si les formes diffèrent, ou s'il manque des pixels de
            défaut ou des pixels normaux.
    """
    flat_maps, flat_masks = _flatten_checked(maps, masks)

    regions = defect_regions(masks)
    normal = ~flat_masks

    thresholds = np.linspace(flat_maps.max(), flat_maps.min(), n_thresholds)

    list_fpr: list[float] = []
    list_pro: list[float] = []

    for t in thresholds:
        pred = flat_maps >= t
        fpr = pred[normal].mean()

        list_fpr.append(float(fpr))

        pro = np.mean([pred[region].mean() for region in regions])
        list_pro.append(float(pro))

    return np.array(list_fpr), np.array(list_pro)


def aupro(
    maps: torch.Tensor,
    masks: torch.Tensor,
    *,
    max_fpr: float = 0.3,
    n_thresholds: int = 200,
) -> float:
    """Calcule l'AUPRO : couverture moyenne des défauts jusqu'à ``max_fpr`` de fausses alarmes.

    L'aire sous la courbe PRO, entre 0 et ``max_fpr``, est divisée par
    ``max_fpr`` : le résultat est la couverture moyenne des défauts sur cette
    plage, chaque défaut ayant le même poids. Il vaut 1 pour une localisation
    parfaite, et environ ``max_fpr / 2`` pour des scores au hasard.

    Args:
        maps: Cartes de chaleur de forme ``(N, H, W)``.
        masks: Masques booléens de même forme, True sur les pixels de défaut.
        max_fpr: Borne de la plage de fausses alarmes intégrée ; 0,3 par
            convention sur MVTec AD.
        n_thresholds: Nombre de seuils de la courbe PRO.

    Returns:
        L'AUPRO, entre 0 et 1.

    Raises:
        ValueError: Si ``max_fpr`` n'est pas dans ]0, 1], si les formes
            diffèrent, ou s'il manque des pixels de défaut ou des pixels normaux.
    """
    if not 0 < max_fpr <= 1:
        raise ValueError(f"max_fpr doit être dans ]0, 1], reçu : {max_fpr}.")

    fpr, pro = pro_curve(maps, masks, n_thresholds=n_thresholds)

    # aucun seuil ne tombe pile sur max_fpr : on estime le PRO à cette borne
    pro_at_max = np.interp(max_fpr, fpr, pro)

    keep = fpr <= max_fpr

    x = np.append(fpr[keep], max_fpr)
    y = np.append(pro[keep], pro_at_max)

    area = np.trapezoid(y, x)
    return float(area / max_fpr)


def defect_hit_rate(
    maps: torch.Tensor, masks: torch.Tensor, *, max_fpr: float = 0.05
) -> float:
    """Calcule la part des défauts signalés à un taux de fausses alarmes donné.

    Le seuil est choisi pour que ``max_fpr`` des pixels normaux le dépassent
    (le centile ``1 - max_fpr`` des pixels normaux). Un défaut est signalé si
    au moins un de ses pixels atteint ce seuil : la carte montre alors
    l'endroit du défaut, même si elle n'en couvre qu'une partie. La mesure
    est faite par défaut, comme l'AUPRO, mais elle ne regarde pas la part
    couverte : elle distingue des défauts tous un peu couverts de défauts
    couverts pour les uns et oubliés pour les autres.

    Args:
        maps: Cartes de chaleur de forme ``(N, H, W)``.
        masks: Masques booléens de même forme, True sur les pixels de défaut.
        max_fpr: Part des pixels normaux allumés à tort, dans ]0, 1].

    Returns:
        La part des défauts signalés, entre 0 et 1.

    Raises:
        ValueError: Si ``max_fpr`` n'est pas dans ]0, 1], si les formes
            diffèrent, ou s'il manque des pixels de défaut ou des pixels normaux.
    """
    if not 0 < max_fpr <= 1:
        raise ValueError(f"max_fpr doit être dans ]0, 1], reçu : {max_fpr}.")

    flat_maps, flat_masks = _flatten_checked(maps, masks)
    normal = ~flat_masks

    threshold = np.quantile(flat_maps[normal], 1 - max_fpr)

    regions = defect_regions(masks)

    hits = sum(flat_maps[region].max() >= threshold for region in regions)
    return hits / len(regions)


def peak_distances(maps: torch.Tensor, masks: torch.Tensor) -> np.ndarray:
    """Mesure, pour chaque image, la distance entre le pic de sa carte et le défaut.

    Le pic est le pixel le plus chaud de la carte. Sa distance au pixel de
    défaut le plus proche dit si la carte montre le bon endroit : 0 si le pic
    est sur le défaut, quelques pixels s'il est juste à côté (la grille des
    patchs a un pas de 8 pixels), des dizaines s'il est ailleurs.

    Args:
        maps: Cartes de chaleur de forme ``(N, H, W)``.
        masks: Masques booléens de même forme, True sur les pixels de défaut.

    Returns:
        Un tableau de ``N`` distances en pixels, dans l'ordre des images ;
        ``nan`` pour une image normale, qui n'a pas de défaut.

    Raises:
        ValueError: Si les formes diffèrent.
    """

    _check_shapes(maps, masks)

    maps_np = maps.cpu().numpy()
    masks_np = masks.cpu().numpy()
    distances = np.full(len(maps_np), np.nan)

    for i, (m, mask) in enumerate(zip(maps_np, masks_np, strict=True)):
        if mask.any():
            row, col = np.unravel_index(m.argmax(), m.shape)
            dist = ndimage.distance_transform_edt(~mask)
            distances[i] = dist[row, col]

    return distances
