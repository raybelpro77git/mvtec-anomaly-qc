"""Tests unitaires pour le module anomaly_qc.deployment.api."""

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
