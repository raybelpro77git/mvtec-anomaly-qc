"""API HTTP exposant le détecteur d'anomalies AnomalyDetector.

Ce module définit les schémas de réponse et la fabrique d'application FastAPI
permettant d'interroger le service de contrôle qualité via HTTP.
"""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from anomaly_qc.deployment.predictor import AnomalyDetector


class HealthResponse(BaseModel):
    """Réponse JSON de la route de vérification de l'état du service.

    Attributes:
        status: Toujours "ok" : si le détecteur n'avait pas pu se charger, le
            serveur n'aurait pas démarré et ne répondrait pas du tout.
        categories: Liste triée des catégories chargées par le détecteur.
    """

    status: Literal["ok"]
    categories: list[str]


def create_app(detector: AnomalyDetector) -> FastAPI:
    """Construit et configure l'application FastAPI branchée sur un détecteur.

    Args:
        detector: Instance de ``AnomalyDetector`` déjà initialisée et prête
            pour l'inférence.

    Returns:
        L'application FastAPI configurée avec la route ``GET /health``.
    """
    app = FastAPI(title="Contrôle qualité par détection d'anomalies", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Indique si l'API est prête et liste les catégories chargées."""
        return HealthResponse(status="ok", categories=detector.categories)

    return app
