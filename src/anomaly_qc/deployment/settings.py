"""Lecture des réglages de déploiement depuis les variables d'environnement.

Ce module ne déclenche aucun chargement à l'import : il peut être importé sans
risque dans les tests unitaires comme dans le point d'entrée Uvicorn.
"""

from collections.abc import Mapping
from pathlib import Path

import torch


def settings_from_env(
    environ: Mapping[str, str],
) -> tuple[Path, list[str], torch.device]:
    """Lit les réglages de déploiement depuis un dictionnaire d'environnement.

    Passer ``environ`` en paramètre (plutôt que lire ``os.environ`` directement)
    permet aux tests de fournir un simple dictionnaire sans modifier
    l'environnement réel.

    Args:
        environ: Mapping contenant les variables d'environnement éventuelles
            (``ARTIFACTS_DIR``, ``CATEGORIES``, ``DEVICE``).

    Returns:
        Un tuple ``(artifacts_dir, categories, device)`` avec les valeurs lues
        ou leurs valeurs par défaut.
    """
    artifacts_dir = Path(environ.get("ARTIFACTS_DIR", "artifacts"))

    raw_categories = environ.get("CATEGORIES", "carpet,hazelnut,screw")
    # strip() tolère les espaces ("carpet, screw") ; le if ignore une
    # virgule en trop ("carpet,,screw" ou une virgule finale).
    categories = [c.strip() for c in raw_categories.split(",") if c.strip()]

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(environ.get("DEVICE", default_device))

    return artifacts_dir, categories, device
