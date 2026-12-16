"""Tests de l'inventaire MVTec AD sur un mini dataset synthétique."""

from pathlib import Path

import pytest

from anomaly_qc.data.inventory import build_inventory


def test_build_inventory_counts(fake_mvtec: Path) -> None:
    """Vérifie les lignes produites et leurs comptes sur un dataset valide.

    Args:
        fake_mvtec: Racine du mini dataset.
    """
    df = build_inventory(fake_mvtec, ["toy"])

    assert len(df) == 3
    assert (df["category"] == "toy").all()

    indexed = df.set_index(["split", "defect_type"])
    assert set(indexed.index) == {
        ("train", "good"),
        ("test", "cut"),
        ("test", "good"),
    }

    expected = {
        ("train", "good"): (3, 0, "8x8"),
        ("test", "cut"): (2, 2, "8x8"),
        ("test", "good"): (2, 0, "8x8"),
    }
    for key, (n_images, n_masks, resolutions) in expected.items():
        row = indexed.loc[key]
        assert row["n_images"] == n_images
        assert row["n_masks"] == n_masks
        assert row["resolutions"] == resolutions


def test_missing_mask_raises(fake_mvtec: Path) -> None:
    """Vérifie qu'un masque supprimé lève une ValueError qui nomme l'image.

    Args:
        fake_mvtec: Racine du mini dataset.
    """
    # Un seul masque supprimé sur deux : le message doit désigner la bonne
    # image, pas seulement signaler un problème.
    mask_path = fake_mvtec / "toy" / "ground_truth" / "cut" / "001_mask.png"
    mask_path.unlink()

    with pytest.raises(ValueError, match="Masques manquants") as exc_info:
        build_inventory(fake_mvtec, ["toy"])

    assert "001.png" in str(exc_info.value)


def test_unknown_category_raises(fake_mvtec: Path) -> None:
    """Vérifie qu'une catégorie inexistante lève une ValueError qui la nomme.

    Args:
        fake_mvtec: Racine du mini dataset.
    """
    # "toyy" simule une faute de frappe, le cas que l'erreur doit attraper.
    with pytest.raises(ValueError, match="Catégorie introuvable") as exc_info:
        build_inventory(fake_mvtec, ["toyy"])

    assert "toyy" in str(exc_info.value)
