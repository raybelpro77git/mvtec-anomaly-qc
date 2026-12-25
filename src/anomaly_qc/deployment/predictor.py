"""Prédiction d'anomalie et génération de carte de chaleur pour le déploiement.

Ce module regroupe les structures de données et la logique d'inférence utilisées
par l'API pour évaluer une image à partir des artefacts d'une catégorie.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.deployment.artifacts import load_category_artifacts
from anomaly_qc.models.patchcore import (
    PatchFeatureExtractor,
    anomaly_maps,
    upsample_maps,
)


@dataclass(frozen=True)
class Prediction:
    """Résultat immuable d'une prédiction sur une image.

    Attributes:
        category: Nom de la catégorie évaluée.
        score: Score d'anomalie, correspondant au maximum de la carte 28 × 28,
            calculé comme à l'évaluation.
        threshold: Seuil de décision de la catégorie, lu dans config.json.
        is_defective: Indique si la pièce est jugée défectueuse (score >= threshold,
            même règle qu'en V3).
        heatmap: Carte de chaleur agrandie et lissée, de taille 224 × 224.
        heatmap_vmin: Borne basse de l'échelle de couleur de la catégorie, lue
            dans config.json (médiane des pixels normaux de validation).
        heatmap_vmax: Borne haute de cette échelle (maximum observé en
            validation). Les deux servent uniquement à l'affichage.
    """

    category: str
    score: float
    threshold: float
    is_defective: bool
    heatmap: np.ndarray
    heatmap_vmin: float
    heatmap_vmax: float


class AnomalyDetector:
    """Détecteur d'anomalies prêt pour l'inférence sur une ou plusieurs catégories.

    L'extracteur de features et les banques de mémoire sont lourds : ils sont
    donc chargés une seule fois à l'initialisation plutôt qu'à chaque requête,
    ce qui évite de ralentir considérablement l'API.
    """

    def __init__(
        self,
        artifacts_dir: Path,
        categories: list[str],
        device: torch.device,
        extractor: PatchFeatureExtractor | None = None,
    ) -> None:
        """Charge l'extracteur et les artefacts de chaque catégorie.

        Args:
            artifacts_dir: Dossier racine contenant les sous-dossiers par catégorie.
            categories: Liste des catégories à charger pour l'inférence.
            device: Périphérique cible (CPU ou GPU) pour l'extracteur et les banques.
            extractor: Extracteur optionnel déjà instancié (utile dans les tests
                pour passer ``PatchFeatureExtractor(pretrained=False)`` sans
                télécharger les poids ImageNet). S'il vaut ``None``, un nouvel
                extracteur par défaut est créé.

        Raises:
            FileNotFoundError: Si un artefact (memory.pt ou config.json) manque
                pour l'une des catégories (propagée depuis load_category_artifacts).
            ValueError: Si categories est vide, ou si la dimension des features
                d'une banque ne correspond pas à son config.json (propagée depuis
                load_category_artifacts).
        """
        # Sans catégorie, le détecteur ne pourrait rien prédire : mieux vaut
        # échouer au démarrage de l'API qu'à la première requête.
        if not categories:
            raise ValueError("Au moins une catégorie est nécessaire.")

        self.device = device

        if extractor is None:
            extractor = PatchFeatureExtractor()
        self.extractor = extractor.to(device).eval()

        self._models: dict[str, tuple[torch.Tensor, dict]] = {}
        for category in categories:
            self._models[category] = load_category_artifacts(
                artifacts_dir / category, device
            )
        # Construites une fois : elles ne dépendent que de la taille d'image
        # de la catégorie, pas de l'image prédite.
        self._transforms = {
            category: build_transforms(train=False, image_size=config["image_size"])
            for category, (_, config) in self._models.items()
        }

    @property
    def categories(self) -> list[str]:
        """Liste triée des catégories chargées par le détecteur.

        Returns:
            Les noms des catégories chargées, triés par ordre alphabétique.
            C'est une copie : la modifier ne change pas le détecteur.
        """
        return sorted(self._models)

    @torch.no_grad()
    def predict(self, image: Image.Image, category: str) -> Prediction:
        """Évalue une image et renvoie son score, la décision et la carte de chaleur.

        Le calcul est celui de l'évaluation (anomaly_maps puis upsample_maps) :
        l'API se comporte comme le modèle mesuré par la V3.

        Args:
            image: Image PIL, dans n'importe quel mode (RGB, niveaux de gris, RGBA).
            category: Catégorie de la pièce, parmi celles chargées.

        Returns:
            La prédiction : score, seuil, décision, carte 224 × 224
            en lecture seule et échelle de couleur de la catégorie.

        Raises:
            ValueError: Si la catégorie n'a pas été chargée.
        """
        if category not in self._models:
            available = ", ".join(self.categories)
            raise ValueError(
                f"Catégorie inconnue '{category}'. Catégories chargées : {available}"
            )

        memory, config = self._models[category]

        # Une image envoyée par un utilisateur peut être en niveaux de gris
        # ou avoir un canal de transparence (RGBA).
        rgb_image = image.convert("RGB")
        transform = self._transforms[category]
        x = transform(rgb_image).unsqueeze(0).to(self.device)

        features = self.extractor(x)
        maps = anomaly_maps(features, memory)
        score = float(maps.amax())

        heatmap = (
            upsample_maps(
                maps, size=config["image_size"], sigma=config["heatmap_sigma"]
            )[0]
            .cpu()
            .numpy()
        )
        heatmap.setflags(write=False)

        threshold = config["threshold"]
        return Prediction(
            category=category,
            score=score,
            threshold=threshold,
            is_defective=score >= threshold,
            heatmap=heatmap,
            heatmap_vmin=config["heatmap_vmin"],
            heatmap_vmax=config["heatmap_vmax"],
        )
