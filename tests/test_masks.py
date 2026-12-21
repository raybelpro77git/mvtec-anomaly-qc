"""Tests unitaires pour les utilitaires de masques MVTec AD."""

from pathlib import Path

import pytest

from anomaly_qc.data.dataset import load_samples
from anomaly_qc.data.masks import mask_path_for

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
