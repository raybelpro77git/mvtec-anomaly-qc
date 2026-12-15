from pathlib import Path

import pytest
from PIL import Image

from anomaly_qc.data.inventory import build_inventory


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> Path:
    """Crée un mini dataset MVTec AD valide dans un dossier temporaire."""
    toy = tmp_path / "toy"

    train_good = toy / "train" / "good"
    test_good = toy / "test" / "good"
    test_cut = toy / "test" / "cut"
    gt_cut = toy / "ground_truth" / "cut"

    for folder in (train_good, test_good, test_cut, gt_cut):
        folder.mkdir(parents=True)

    for i in range(3):
        Image.new("RGB", (8, 8)).save(train_good / f"{i:03d}.png")

    for i in range(2):
        Image.new("RGB", (8, 8)).save(test_good / f"{i:03d}.png")
        Image.new("RGB", (8, 8)).save(test_cut / f"{i:03d}.png")
        Image.new("L", (8, 8)).save(gt_cut / f"{i:03d}_mask.png")

    return tmp_path


def test_build_inventory_counts(fake_mvtec: Path) -> None:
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
    mask_path = fake_mvtec / "toy" / "ground_truth" / "cut" / "001_mask.png"
    mask_path.unlink()

    with pytest.raises(ValueError, match="Masques manquants") as exc_info:
        build_inventory(fake_mvtec, ["toy"])

    assert "001.png" in str(exc_info.value)


def test_unknown_category_raises(fake_mvtec: Path) -> None:
    with pytest.raises(ValueError, match="Catégorie introuvable") as exc_info:
        build_inventory(fake_mvtec, ["toyy"])

    assert "toyy" in str(exc_info.value)
