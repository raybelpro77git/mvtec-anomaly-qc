"""Tests unitaires pour le module anomaly_qc.deployment.predictor."""

from pathlib import Path

import pytest
import torch
from PIL import Image

from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.deployment.artifacts import save_category_artifacts
from anomaly_qc.deployment.predictor import AnomalyDetector
from anomaly_qc.models.patchcore import PatchFeatureExtractor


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
    }
    save_category_artifacts(tmp_path / "toy", memory, config)

    detector = AnomalyDetector(
        tmp_path, ["toy"], torch.device("cpu"), extractor=extractor
    )
    return detector, image


def test_predict_returns_expected_shapes(
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie le format, le type du score et l'immutabilité de la carte.

    Args:
        detector_and_image: Détecteur et image fournis par la fixture.
    """
    detector, image = detector_and_image

    prediction = detector.predict(image, "toy")

    assert prediction.heatmap.shape == (224, 224)
    assert isinstance(prediction.score, float)
    assert not prediction.heatmap.flags.writeable


def test_known_image_scores_near_zero(
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie qu'une image présente dans la banque obtient un score proche de 0.

    La tolérance abs=0.05 est nécessaire car cdist calcule les distances par
    multiplication de matrices, et les arrondis flottants laissent environ 0,02.

    Args:
        detector_and_image: Détecteur et image fournis par la fixture.
    """
    detector, image = detector_and_image

    prediction = detector.predict(image, "toy")

    assert prediction.score == pytest.approx(0, abs=0.05)
    assert not prediction.is_defective


def test_different_image_is_defective(
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie qu'une image absente de la banque est jugée défectueuse selon le seuil.

    Le test est fiable car, avec des poids aléatoires, le score d'une image
    blanche est d'au moins 19 environ, très loin au-dessus du seuil de 0,5.

    Args:
        detector_and_image: Détecteur et image fournis par la fixture.
    """
    detector, _ = detector_and_image
    white_image = Image.new("RGB", (64, 64), (255, 255, 255))

    prediction = detector.predict(white_image, "toy")

    assert prediction.is_defective
    assert prediction.threshold == 0.5
    assert prediction.is_defective == (prediction.score >= prediction.threshold)


def test_unknown_category_raises(
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie qu'une catégorie non chargée lève une ValueError explicite.

    On vérifie le contenu du message (et pas seulement le type de l'erreur) :
    il doit citer la catégorie demandée puis les catégories chargées. Ce sont
    les deux informations utiles à quelqu'un qui se trompe de nom en appelant
    l'API.

    Args:
        detector_and_image: Détecteur et image fournis par la fixture.
    """
    detector, image = detector_and_image

    with pytest.raises(ValueError, match="carpet.*toy"):
        detector.predict(image, "carpet")


def test_non_rgb_images_are_converted(
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie que predict convertit les images RGBA et en niveaux de gris.

    Sans image.convert("RGB") dans predict, une image en niveaux de gris
    donnerait un tenseur à 1 canal et une image RGBA un tenseur à 4 canaux :
    le ResNet, qui attend 3 canaux, planterait dans les deux cas. En gris, la
    couleur est perdue : l'image ne ressemble plus à celle de la banque, donc
    on compare son score à celui de sa conversion RGB, pas à 0.

    Args:
        detector_and_image: Détecteur et image fournis par la fixture.
    """
    detector, image = detector_and_image

    rgba_prediction = detector.predict(image.convert("RGBA"), "toy")
    assert rgba_prediction.score == pytest.approx(0, abs=0.05)

    gray = image.convert("L")
    gray_prediction = detector.predict(gray, "toy")
    expected_prediction = detector.predict(gray.convert("RGB"), "toy")
    assert gray_prediction.score == pytest.approx(expected_prediction.score)


def test_categories_lists_loaded_categories(
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie que la propriété categories expose les catégories chargées.

    Args:
        detector_and_image: Détecteur et image fournis par la fixture.
    """
    detector, _ = detector_and_image

    assert detector.categories == ["toy"]
