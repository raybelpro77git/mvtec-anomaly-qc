from pathlib import Path

import pytest
import torch
from PIL import Image

from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.deployment.artifacts import save_category_artifacts
from anomaly_qc.deployment.predictor import AnomalyDetector
from anomaly_qc.models.patchcore import PatchFeatureExtractor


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


@pytest.fixture
def detector_and_image(tmp_path: Path) -> tuple[AnomalyDetector, Image.Image]:
    """Prépare un détecteur minimal et l'image ayant servi à construire sa banque.

    La banque contient les patchs de l'image elle-même : chacun y trouve son
    double exact, ce qui permet de tester le score sans vrais artefacts.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.

    Returns:
        Le détecteur, chargé avec la catégorie "toy", et l'image.
    """
    # Avec pretrained=False, les poids changent à chaque lancement : fixer la
    # graine rend les scores identiques d'un lancement à l'autre pour faciliter
    # le débogage si un test échoue un jour.
    torch.manual_seed(0)
    extractor = PatchFeatureExtractor(pretrained=False).eval()
    image = Image.new("RGB", (64, 64), (120, 80, 40))

    x = build_transforms(train=False)(image).unsqueeze(0)
    with torch.no_grad():
        memory = extractor(x).permute(0, 2, 3, 1).reshape(-1, 384)

    config = {
        "feature_dim": 384,
        "image_size": 224,
        "heatmap_sigma": 4.0,
        "threshold": 0.5,
        "heatmap_vmin": 0.0,
        "heatmap_vmax": 1.0,
    }
    # Sous-dossier dédié : fake_mvtec crée aussi tmp_path / "toy", les deux
    # fixtures ne doivent pas écrire dans le même dossier.
    artifacts_dir = tmp_path / "artifacts"
    save_category_artifacts(artifacts_dir / "toy", memory, config)

    detector = AnomalyDetector(
        artifacts_dir, ["toy"], torch.device("cpu"), extractor=extractor
    )
    return detector, image
