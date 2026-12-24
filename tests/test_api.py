"""Tests unitaires pour le module anomaly_qc.deployment.api."""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anomaly_qc.deployment.api import create_app
from anomaly_qc.deployment.predictor import AnomalyDetector


@pytest.fixture
def client(detector_and_image: tuple[AnomalyDetector, Image.Image]) -> TestClient:
    """Construit un client HTTP de test branché sur le détecteur minimal.

    Args:
        detector_and_image: Détecteur « toy » et image fournis par conftest.py.

    Returns:
        Un ``TestClient`` FastAPI permettant d'appeler l'API sans lancer de serveur.
    """
    detector, _ = detector_and_image
    return TestClient(create_app(detector))


def test_health_lists_loaded_categories(client: TestClient) -> None:
    """Vérifie que GET /health renvoie un code 200 et le JSON exact attendu.

    Comparer tout le JSON d'un coup vérifie aussi que la réponse ne contient
    aucun champ en trop.

    Args:
        client: Client HTTP de test fourni par la fixture.
    """
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "categories": ["toy"]}


def test_predict_returns_scores_and_heatmap_png(
    client: TestClient,
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie le cas normal de POST /predict : schéma JSON, score et carte PNG.

    L'image envoyée est celle qui a servi à construire la banque : le score doit
    donc être proche de 0 et la pièce jugée non défectueuse. Le test vérifie
    aussi que la réponse ne contient aucun champ en trop (vmin/vmax ne fuient
    pas) et que le base64 se relit bien comme une image PNG de 224 × 224.

    Args:
        client: Client HTTP de test FastAPI branché sur le détecteur de la fixture.
        detector_and_image: Fixture fournissant le détecteur chargé et l'image
            ayant servi à construire sa banque.
    """
    _, image = detector_and_image
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    response = client.post(
        "/predict",
        files={"file": ("piece.png", buffer.getvalue(), "image/png")},
        data={"category": "toy"},
    )

    assert response.status_code == 200
    body = response.json()

    assert set(body) == {
        "category",
        "score",
        "threshold",
        "is_defective",
        "heatmap_png",
    }
    assert body["category"] == "toy"
    assert body["threshold"] == 0.5
    assert body["is_defective"] is False
    assert body["score"] == pytest.approx(0, abs=0.05)

    heatmap_image = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png"])))
    assert heatmap_image.format == "PNG"
    assert heatmap_image.size == (224, 224)
