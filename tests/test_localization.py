"""Tests unitaires pour les métriques de localisation des défauts."""

import numpy as np
import pytest
import torch

from anomaly_qc.evaluation.localization import (
    aupro,
    defect_hit_rate,
    defect_regions,
    peak_distances,
    pixel_auroc,
    pro_curve,
)


@pytest.fixture
def example_map_and_mask() -> tuple[torch.Tensor, torch.Tensor]:
    """Renvoie l'exemple 4×4 (1 image) avec un défaut 2×2 au centre."""
    maps = torch.tensor(
        [
            [
                [1.2, 1.5, 1.1, 0.9],
                [1.4, 6.8, 7.3, 1.6],
                [1.0, 5.1, 3.2, 2.9],
                [0.8, 1.3, 1.7, 1.1],
            ]
        ]
    )
    masks = torch.zeros(1, 4, 4, dtype=torch.bool)
    masks[0, 1:3, 1:3] = True  # les 4 pixels du défaut
    return maps, masks


def test_pixel_auroc_perfect_separation(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Tous les pixels de défaut (≥ 3,2) dépassent les pixels normaux (≤ 2,9)."""
    maps, masks = example_map_and_mask

    assert pixel_auroc(maps, masks) == 1.0


def test_pixel_auroc_matches_pair_count(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Vérifie le calcul exact : 46 paires bien ordonnées sur 48."""
    maps, masks = example_map_and_mask
    maps[0, 0, 0] = 6.0

    assert pixel_auroc(maps, masks) == pytest.approx(46 / 48)


def test_pixel_auroc_rejects_shape_mismatch(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Vérifie qu'une ValueError est levée si les formes diffèrent."""
    maps, _ = example_map_and_mask
    bad_masks = torch.zeros(1, 4, 5, dtype=torch.bool)

    with pytest.raises(ValueError, match="Formes"):
        pixel_auroc(maps, bad_masks)


@pytest.mark.parametrize("fill_value", [False, True])
def test_pixel_auroc_rejects_single_class(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
    fill_value: bool,
) -> None:
    """Vérifie qu'une ValueError est levée si une seule classe est présente."""
    maps, _ = example_map_and_mask
    masks = torch.full((1, 4, 4), fill_value, dtype=torch.bool)

    with pytest.raises(ValueError, match="au moins"):
        pixel_auroc(maps, masks)


def test_defect_regions_separates_two_defects() -> None:
    """Vérifie que deux taches distinctes sont bien séparées et ordonnées."""
    masks = torch.tensor(
        [
            [
                [1, 1, 0, 0],
                [1, 0, 0, 1],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ]
        ],
        dtype=torch.bool,
    )

    regions = defect_regions(masks)

    assert len(regions) == 2
    np.testing.assert_array_equal(regions[0], np.array([0, 1, 4]))
    np.testing.assert_array_equal(regions[1], np.array([7, 11]))


def test_defect_regions_adds_image_offset() -> None:
    """Vérifie que le décalage i * H * W est bien appliqué aux images suivantes."""
    masks = torch.zeros(2, 4, 4, dtype=torch.bool)
    masks[1, 0, 0] = True  # image 1, position locale 0 -> position globale 16

    regions = defect_regions(masks)

    assert len(regions) == 1
    np.testing.assert_array_equal(regions[0], np.array([16]))


def test_defect_regions_diagonal_pixels_are_joined() -> None:
    """Deux pixels qui ne se touchent que par un coin forment un seul défaut (8 voisins)"""
    masks = torch.zeros(1, 4, 4, dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[0, 1, 1] = True

    regions = defect_regions(masks)

    assert len(regions) == 1


def test_defect_regions_empty_for_normal_images() -> None:
    """Des masques entièrement faux ne produisent aucune région."""
    masks = torch.zeros(2, 4, 4, dtype=torch.bool)

    assert defect_regions(masks) == []


def test_pro_curve_shapes_and_ends(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """La courbe a un point par seuil, et va de 0 à 100 % de pixels allumés."""
    maps, masks = example_map_and_mask

    fpr, pro = pro_curve(maps, masks, n_thresholds=50)

    assert fpr.shape == (50,)
    assert pro.shape == (50,)
    assert fpr[-1] == 1.0
    assert pro[-1] == 1.0
    assert fpr[0] == 0.0


def test_pro_curve_gives_equal_weight_to_each_defect() -> None:
    """Un grand défaut détecté et un petit défaut raté doivent donner PRO = 0,5."""
    masks = torch.zeros(1, 10, 10, dtype=torch.bool)
    masks[0, 0:5, 0:5] = True  # grand défaut : 25 pixels
    masks[0, 8, 8] = True  # petit défaut : 1 pixel
    maps = torch.zeros(1, 10, 10)
    maps[0, 0:5, 0:5] = 1.0  # le grand défaut est allumé, le petit non

    _, pro = pro_curve(maps, masks, n_thresholds=50)

    # Au premier seuil (1.0), recouvrement = 1.0 pour le grand et 0.0 pour le petit
    assert pro[0] == pytest.approx(0.5)


def test_pro_curve_is_monotonic(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Quand le seuil baisse, FPR et PRO ne doivent jamais diminuer."""
    maps, masks = example_map_and_mask

    fpr, pro = pro_curve(maps, masks, n_thresholds=50)

    assert np.all(np.diff(fpr) >= 0)
    assert np.all(np.diff(pro) >= 0)


@pytest.mark.parametrize("max_fpr", [0.3, 0.05])
def test_aupro_perfect_localization(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
    max_fpr: float,
) -> None:
    """Tous les pixels de défaut sont couverts avant la première fausse alarme."""
    maps, masks = example_map_and_mask

    assert aupro(maps, masks, max_fpr=max_fpr) == pytest.approx(1.0)


def test_aupro_worst_localization() -> None:
    """Le défaut a le score le plus bas : sur [0 ; 0,3], le PRO vaut 0 partout."""
    masks = torch.zeros(1, 2, 2, dtype=torch.bool)
    masks[0, 0, 0] = True  # 1 pixel de défaut
    maps = torch.tensor([[[0.0, 1.0], [2.0, 3.0]]])  # défaut à 0, normaux à 1, 2, 3

    assert aupro(maps, masks, max_fpr=0.3) == pytest.approx(0.0)


@pytest.mark.parametrize("max_fpr", [0.0, -0.1, 1.5])
def test_aupro_rejects_invalid_max_fpr(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
    max_fpr: float,
) -> None:
    """Vérifie qu'une ValueError est levée si max_fpr n'est pas dans ]0, 1]."""
    maps, masks = example_map_and_mask

    with pytest.raises(ValueError, match="max_fpr"):
        aupro(maps, masks, max_fpr=max_fpr)


def test_defect_hit_rate_perfect(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Tous les pixels de défaut dépassent les pixels normaux : la part des défauts signalés vaut 1,0."""
    maps, masks = example_map_and_mask

    assert defect_hit_rate(maps, masks) == 1.0


def test_defect_hit_rate_counts_forgotten_defects() -> None:
    """Un défaut signalé et un défaut oublié : la part des défauts signalés vaut 0,5."""
    torch.manual_seed(0)
    maps = torch.rand(1, 10, 10)  # pixels normaux entre 0 et 1
    masks = torch.zeros(1, 10, 10, dtype=torch.bool)
    masks[0, 1, 1] = True  # défaut signalé
    maps[0, 1, 1] = 5.0
    masks[0, 8, 8] = True  # défaut oublié
    maps[0, 8, 8] = -1.0

    assert defect_hit_rate(maps, masks) == 0.5


def test_defect_hit_rate_ignores_coverage() -> None:
    """Un seul pixel chaud suffit à signaler un grand défaut de 5 × 5."""
    torch.manual_seed(0)
    maps = torch.rand(1, 10, 10)  # pixels normaux entre 0 et 1
    masks = torch.zeros(1, 10, 10, dtype=torch.bool)
    masks[0, 0:5, 0:5] = True  # grand défaut de 25 pixels
    maps[0, 0, 0] = 5.0  # un seul pixel chaud dans tout le défaut

    # Contrairement à l'AUPRO (qui pénaliserait une couverture de 1/25 = 4 %
    # à ce seuil), la part des défauts signalés vaut 1,0 dès qu'un seul pixel est détecté.
    assert defect_hit_rate(maps, masks) == 1.0


@pytest.mark.parametrize("max_fpr", [0.0, -0.1, 1.5])
def test_defect_hit_rate_rejects_invalid_max_fpr(
    example_map_and_mask: tuple[torch.Tensor, torch.Tensor],
    max_fpr: float,
) -> None:
    """Vérifie qu'une ValueError est levée si max_fpr n'est pas dans ]0, 1]."""
    maps, masks = example_map_and_mask

    with pytest.raises(ValueError, match="max_fpr"):
        defect_hit_rate(maps, masks, max_fpr=max_fpr)


def test_peak_distances_zero_on_defect() -> None:
    """Lorsque le pic coïncide avec le pixel de défaut, la distance vaut 0."""
    masks = torch.zeros(1, 10, 10, dtype=torch.bool)
    masks[0, 5, 5] = True
    maps = torch.zeros(1, 10, 10)
    maps[0, 5, 5] = 1.0

    distances = peak_distances(maps, masks)

    assert distances[0] == 0.0


def test_peak_distances_measures_pixels() -> None:
    """Un pic décalé de (3, 4) pixels du défaut donne une distance euclidienne de 5."""
    masks = torch.zeros(1, 10, 10, dtype=torch.bool)
    masks[0, 5, 5] = True
    maps = torch.zeros(1, 10, 10)
    maps[0, 8, 9] = 1.0  # 3 pixels plus bas, 4 pixels à droite

    distances = peak_distances(maps, masks)

    assert distances[0] == pytest.approx(5.0)


def test_peak_distances_nan_for_normal_images() -> None:
    """Une image normale reçoit nan tandis qu'une image défectueuse a une distance finie."""
    masks = torch.zeros(2, 10, 10, dtype=torch.bool)
    masks[0, 5, 5] = True  # première image avec défaut, seconde normale
    maps = torch.zeros(2, 10, 10)
    maps[0, 5, 5] = 1.0

    distances = peak_distances(maps, masks)

    assert not np.isnan(distances[0])
    assert np.isnan(distances[1])


def test_peak_distances_rejects_shape_mismatch() -> None:
    """Vérifie qu'une ValueError est levée si les cartes et masques diffèrent en forme."""
    maps = torch.zeros(1, 10, 10)
    masks = torch.zeros(1, 8, 8, dtype=torch.bool)

    with pytest.raises(ValueError, match="Formes"):
        peak_distances(maps, masks)
