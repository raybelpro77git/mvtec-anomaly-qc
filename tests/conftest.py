from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> Path:
    """Crée un mini dataset MVTec AD valide dans un dossier temporaire.

    Une catégorie "toy" : 3 images train/good, 2 images test/good, 2 images
    test/cut et leurs 2 masques.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.

    Returns:
        La racine du dataset, à passer à ``build_inventory`` avec ``["toy"]``.
    """
    toy = tmp_path / "toy"

    train_good = toy / "train" / "good"
    test_good = toy / "test" / "good"
    test_cut = toy / "test" / "cut"
    # Pas de ground_truth/good, comme dans le vrai dataset.
    gt_cut = toy / "ground_truth" / "cut"

    for folder in (train_good, test_good, test_cut, gt_cut):
        folder.mkdir(parents=True)

    # Images 8x8 : assez petites pour des tests rapides ; le test des comptes
    # vérifie aussi que leur résolution est bien lue ("8x8").
    for i in range(3):
        Image.new("RGB", (8, 8)).save(train_good / f"{i:03d}.png")

    for i in range(2):
        Image.new("RGB", (8, 8)).save(test_good / f"{i:03d}.png")
        Image.new("RGB", (8, 8)).save(test_cut / f"{i:03d}.png")
        # Masques en niveaux de gris ("L"), comme ceux de MVTec AD.
        Image.new("L", (8, 8)).save(gt_cut / f"{i:03d}_mask.png")

    return tmp_path
