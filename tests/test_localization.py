"""Tests unitaires pour les métriques de localisation des défauts."""

import pytest
import torch

from anomaly_qc.evaluation.localization import pixel_auroc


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
