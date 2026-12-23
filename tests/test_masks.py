"""Tests unitaires pour les utilitaires de masques MVTec AD."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from anomaly_qc.data.dataset import load_samples
from anomaly_qc.data.masks import load_mask, load_masks, mask_path_for

# Chemin calculé depuis ce fichier, comme dans test_splits.py
SPLITS_DIR = Path(__file__).resolve().parent.parent / "splits"
SPLIT_FILES = sorted(SPLITS_DIR.glob("*/fold_*.json"))

ALL_SETS = [
    "train_normal",
    "val_normal",
    "train_defect",
    "val_defect",
    "test_seen",
    "test_unseen",
]


@pytest.fixture
def fake_mask_root(tmp_path: Path) -> Path:
    """Crée une racine MVTec AD minimale contenant un seul masque de défaut."""
    mask_dir = tmp_path / "carpet" / "ground_truth" / "color"
    mask_dir.mkdir(parents=True)
    pixels = np.zeros((100, 100), dtype=np.uint8)
    pixels[20:60, 30:70] = 255  # un carré blanc : le défaut
    Image.fromarray(pixels).save(mask_dir / "000_mask.png")
    return tmp_path


def test_mask_path_for_defect() -> None:
    """Vérifie le chemin de masque généré pour une image de défaut."""
    assert (
        mask_path_for("carpet/test/color/000.png")
        == "carpet/ground_truth/color/000_mask.png"
    )


@pytest.mark.parametrize(
    "rel_path",
    [
        "carpet/test/good/003.png",
        "carpet/train/good/017.png",
    ],
)
def test_mask_path_for_normal_is_none(rel_path: str) -> None:
    """Vérifie que les images normales (test et train) renvoient None."""
    assert mask_path_for(rel_path) is None


@pytest.mark.parametrize(
    "rel_path",
    [
        "carpet/train/color/000.png",
        "carpet/color/000.png",
    ],
)
def test_mask_path_for_rejects_unexpected_paths(rel_path: str) -> None:
    """Vérifie qu'une ValueError est levée pour les chemins invalides."""
    with pytest.raises(ValueError, match="invalide"):
        mask_path_for(rel_path)


def test_every_committed_defect_has_a_valid_mask_path() -> None:
    """Vérifie que tous les chemins de défauts des vrais folds sont valides."""
    assert len(SPLIT_FILES) == 14

    for split_path in SPLIT_FILES:
        samples = load_samples(split_path, ALL_SETS)
        for rel_path, label in samples:
            if label == 1:
                result = mask_path_for(rel_path)
                assert result is not None


def test_load_mask_resizes_and_binarises(fake_mask_root: Path) -> None:
    """Vérifie le redimensionnement et la binarisation d'un masque de défaut."""
    mask = load_mask(fake_mask_root, "carpet/test/color/000.png", size=10)

    assert mask.shape == (10, 10)
    assert mask.dtype == torch.bool
    assert mask[4, 5]
    assert not mask[0, 0]


def test_load_mask_normal_is_all_false(tmp_path: Path) -> None:
    """Vérifie qu'une image normale renvoie un masque entièrement à False."""
    mask = load_mask(tmp_path, "carpet/test/good/003.png", size=10)

    assert mask.shape == (10, 10)
    assert mask.dtype == torch.bool
    assert not mask.any()


def test_load_mask_missing_file_raises(tmp_path: Path) -> None:
    """Vérifie qu'une FileNotFoundError est levée si le masque est absent."""
    with pytest.raises(FileNotFoundError):
        load_mask(tmp_path, "carpet/test/color/000.png", size=10)


def test_load_masks_stacks_in_order(fake_mask_root: Path) -> None:
    """Vérifie l'empilement dans l'ordre de samples : une normale, puis un défaut."""
    samples = [("carpet/test/good/000.png", 0), ("carpet/test/color/000.png", 1)]

    masks = load_masks(fake_mask_root, samples, size=10)

    assert masks.shape == (2, 10, 10)
    assert not masks[0].any()  # normal
    assert masks[1, 4, 5]  # défaut


def test_load_masks_rejects_empty_defect_mask(tmp_path: Path) -> None:
    """Vérifie qu'un masque entièrement noir pour un défaut lève une ValueError."""
    mask_path = tmp_path / "carpet" / "ground_truth" / "hole" / "000_mask.png"
    mask_path.parent.mkdir(parents=True)
    Image.new("L", (10, 10), color=0).save(mask_path)

    samples = [("carpet/test/hole/000.png", 1)]

    with pytest.raises(ValueError, match="vide"):
        load_masks(tmp_path, samples, size=10)


def test_load_masks_rejects_empty_samples(fake_mask_root: Path) -> None:
    """Vérifie qu'une ValueError est levée si la liste d'échantillons est vide."""
    with pytest.raises(ValueError, match="Liste d'échantillons vide"):
        load_masks(fake_mask_root, [], size=10)
