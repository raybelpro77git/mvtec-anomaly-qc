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


def _png_bytes(image: Image.Image) -> bytes:
    """Encode une image PIL en octets PNG, comme un fichier envoyé par un client.

    Args:
        image: Image PIL à encoder.

    Returns:
        Les octets (bytes) de l'image au format PNG.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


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

    response = client.post(
        "/predict",
        files={"file": ("piece.png", _png_bytes(image), "image/png")},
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


def test_predict_unknown_category_returns_422(
    client: TestClient,
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie qu'une catégorie non chargée renvoie 422 avec un message clair.

    L'adresse /predict existe ; c'est la valeur d'un champ du formulaire qui est
    invalide, comme pour un champ manquant, d'où 422 et pas 404.

    Args:
        client: Client HTTP de test FastAPI branché sur le détecteur de la fixture.
        detector_and_image: Fixture fournissant le détecteur et l'image de test.
    """
    _, image = detector_and_image

    response = client.post(
        "/predict",
        files={"file": ("piece.png", _png_bytes(image), "image/png")},
        data={"category": "carpet"},
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "carpet" in detail
    assert "toy" in detail


def test_predict_non_image_returns_400(client: TestClient) -> None:
    """Vérifie qu'un fichier qui n'est pas une image renvoie une erreur 400.

    Args:
        client: Client HTTP de test FastAPI branché sur le détecteur de la fixture.
    """
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"pas une image", "text/plain")},
        data={"category": "toy"},
    )

    assert response.status_code == 400
    assert "image" in response.json()["detail"]


def test_predict_truncated_image_returns_400(
    client: TestClient,
    detector_and_image: tuple[AnomalyDetector, Image.Image],
) -> None:
    """Vérifie qu'une image PNG tronquée renvoie une erreur 400.

    Ce test prouve l'utilité de ``image.load()`` : ``Image.open`` ne lit que
    l'en-tête du fichier et réussit sur un PNG coupé en deux. C'est le décodage
    complet forcé par ``load()`` qui détecte l'erreur ici et évite un 500 plus
    tard dans ``predict``.

    Args:
        client: Client HTTP de test FastAPI branché sur le détecteur de la fixture.
        detector_and_image: Fixture fournissant le détecteur et l'image de test.
    """
    _, image = detector_and_image
    png = _png_bytes(image)
    truncated = png[: len(png) // 2]

    response = client.post(
        "/predict",
        files={"file": ("piece.png", truncated, "image/png")},
        data={"category": "toy"},
    )

    assert response.status_code == 400


def test_root_serves_demo_page(client: TestClient) -> None:
    """Vérifie que GET / sert la page de démo en HTML, et non en JSON.

    Sans response_class=HTMLResponse, FastAPI renverrait la page en JSON, entre
    guillemets, et le navigateur afficherait le code au lieu de la page.

    Args:
        client: Client HTTP de test fourni par la fixture.
    """
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<title>" in response.text
