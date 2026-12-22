"""Tests unitaires pour les métriques de localisation des défauts."""

import numpy as np
import pytest
import torch

from anomaly_qc.evaluation.localization import defect_regions, pixel_auroc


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


def test_defect_regions_diagonal_pixels_are_separate() -> None:
    """Deux pixels qui ne se touchent que par un coin forment deux défauts."""
    masks = torch.zeros(1, 4, 4, dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[0, 1, 1] = True

    regions = defect_regions(masks)

    assert len(regions) == 2


def test_defect_regions_empty_for_normal_images() -> None:
    """Des masques entièrement faux ne produisent aucune région."""
    masks = torch.zeros(2, 4, 4, dtype=torch.bool)

    assert defect_regions(masks) == []
