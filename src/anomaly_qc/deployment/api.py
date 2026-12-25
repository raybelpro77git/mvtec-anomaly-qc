"""API HTTP exposant le détecteur d'anomalies AnomalyDetector.

Ce module définit les schémas de réponse et la fabrique d'application FastAPI
permettant d'interroger le service de contrôle qualité via HTTP.
"""

import base64
import io
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

from anomaly_qc.deployment.predictor import AnomalyDetector
from anomaly_qc.deployment.rendering import heatmap_to_png

# Page de démo servie sur /, embarquée dans le paquet (et donc dans l'image).
_DEMO_PAGE = Path(__file__).parent / "static" / "index.html"


class HealthResponse(BaseModel):
    """Réponse JSON de la route de vérification de l'état du service.

    Attributes:
        status: Toujours "ok" : si le détecteur n'avait pas pu se charger, le
            serveur n'aurait pas démarré et ne répondrait pas du tout.
        categories: Liste triée des catégories chargées par le détecteur.
    """

    status: Literal["ok"]
    categories: list[str]


class PredictionResponse(BaseModel):
    """Réponse JSON de la route de prédiction d'anomalie.

    Attributes:
        category: Nom de la catégorie évaluée.
        score: Score d'anomalie global de l'image.
        threshold: Seuil de décision de la catégorie.
        is_defective: Indique si la pièce est jugée défectueuse.
        heatmap_png: Carte de chaleur colorée au format PNG, encodée en base64
            (chaîne ASCII) pour être transportée en JSON et affichée directement.
    """

    category: str
    score: float
    threshold: float
    is_defective: bool
    heatmap_png: str


def create_app(detector: AnomalyDetector) -> FastAPI:
    """Construit et configure l'application FastAPI branchée sur un détecteur.

    Args:
        detector: Instance de ``AnomalyDetector`` déjà initialisée et prête
            pour l'inférence.

    Returns:
        L'application FastAPI configurée avec la page de démo (GET /)
        et les routes GET /health et POST /predict.
    """
    app = FastAPI(title="Contrôle qualité par détection d'anomalies", version="0.1.0")

    # Lue une seule fois, comme le détecteur : pas d'accès disque par requête.
    demo_html = _DEMO_PAGE.read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo() -> str:
        """Sert la page de démo, qui appelle POST /predict depuis le navigateur."""
        return demo_html

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Indique si l'API est prête et liste les catégories chargées."""
        return HealthResponse(status="ok", categories=detector.categories)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(
        file: UploadFile,
        category: Annotated[str, Form()],
    ) -> PredictionResponse:
        """Évalue une image envoyée par formulaire et renvoie le résultat en JSON.

        Args:
            file: Fichier image envoyé dans le formulaire.
            category: Nom de la catégorie de la pièce, passé en champ de formulaire.

        Returns:
            La prédiction complète avec la carte de chaleur PNG encodée en base64.

        Raises:
            HTTPException: 422 si la catégorie n'est pas chargée (le message
                liste les catégories disponibles) ; 400 si le fichier n'est
                pas une image lisible.
        """
        # Vérifiée à part, et avant de lire l'image : un except ValueError autour
        # de predict transformerait aussi un vrai bug interne en erreur client.
        if category not in detector.categories:
            raise HTTPException(
                status_code=422,
                detail=f"Catégorie inconnue '{category}'. Catégories chargées : "
                f"{', '.join(detector.categories)}",
            )

        # Image.open ne lit que l'en-tête : load() force le décodage complet ici,
        # pour qu'une image abîmée donne un 400 et pas un 500 dans predict.
        try:
            image = Image.open(io.BytesIO(file.file.read()))
            image.load()
        except OSError as error:
            raise HTTPException(
                status_code=400,
                detail="Le fichier envoyé n'est pas une image lisible.",
            ) from error

        prediction = detector.predict(image, category)
        png = heatmap_to_png(
            prediction.heatmap, prediction.heatmap_vmin, prediction.heatmap_vmax
        )
        return PredictionResponse(
            category=prediction.category,
            score=prediction.score,
            threshold=prediction.threshold,
            is_defective=prediction.is_defective,
            heatmap_png=base64.b64encode(png).decode("ascii"),
        )

    return app
