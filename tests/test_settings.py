"""Tests unitaires pour le module anomaly_qc.deployment.settings."""

from pathlib import Path

import pytest
import torch

from anomaly_qc.deployment.settings import settings_from_env


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie les valeurs par défaut quand aucune variable n'est fournie.

    La réponse de ``torch.cuda.is_available`` est fixée à ``False`` avec
    ``monkeypatch`` pour que le test soit déterministe sur toutes les machines :
    un PC équipé d'un GPU renverrait ``cuda`` alors que la CI GitHub (sans GPU)
    renvoie ``cpu``.

    Args:
        monkeypatch: Fixture pytest permettant de remplacer temporairement
            ``torch.cuda.is_available`` pendant ce test uniquement.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    artifacts_dir, categories, device = settings_from_env({})

    assert artifacts_dir == Path("artifacts")
    assert categories == ["carpet", "hazelnut", "screw"]
    assert device == torch.device("cpu")


def test_settings_reads_environ() -> None:
    """Vérifie la lecture explicite des trois variables d'environnement.

    La liste de catégories est volontairement mal formatée (espaces superflus et
    virgules vides) pour vérifier que les espaces sont retirés, les entrées
    vides ignorées et l'ordre d'origine conservé. ``DEVICE`` étant fourni
    explicitement, ce test ne dépend pas de la présence d'un GPU.
    """
    environ = {
        "ARTIFACTS_DIR": "/srv/artifacts",
        "CATEGORIES": " screw, carpet,,",
        "DEVICE": "cpu",
    }

    artifacts_dir, categories, device = settings_from_env(environ)

    assert artifacts_dir == Path("/srv/artifacts")
    assert categories == ["screw", "carpet"]
    assert device == torch.device("cpu")
