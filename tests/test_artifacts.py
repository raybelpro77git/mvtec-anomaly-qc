"""Tests de sauvegarde et chargement des artefacts du modèle."""

import json
from pathlib import Path

import pytest
import torch

from anomaly_qc.deployment.artifacts import (
    load_category_artifacts,
    save_category_artifacts,
)


def test_artifacts_round_trip(tmp_path: Path) -> None:
    """Enregistrer puis relire une banque et une config les restitue à l'identique.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    memory = torch.randn(10, 384)
    config = {"category": "carpet", "feature_dim": 384, "threshold": 1.25}

    save_category_artifacts(tmp_path, memory, config)
    loaded_memory, loaded_config = load_category_artifacts(
        tmp_path, device=torch.device("cpu")
    )

    assert torch.equal(loaded_memory, memory)
    assert loaded_config == config


def test_load_missing_memory_raises(tmp_path: Path) -> None:
    """Supprimer memory.pt avant le chargement lève une FileNotFoundError.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    memory = torch.randn(5, 384)
    config = {"feature_dim": 384}

    save_category_artifacts(tmp_path, memory, config)
    (tmp_path / "memory.pt").unlink()

    with pytest.raises(FileNotFoundError, match=r"build_artifacts\.py"):
        load_category_artifacts(tmp_path, device=torch.device("cpu"))


def test_load_mismatched_feature_dim_raises(tmp_path: Path) -> None:
    """Une config modifiée après coup avec un mauvais feature_dim lève une ValueError.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    # 1. Enregistrer une banque et une config valides
    memory = torch.randn(8, 384)
    save_category_artifacts(tmp_path, memory, {"feature_dim": 384})

    # 2. Simuler une config abîmée ou venue d'une autre construction
    (tmp_path / "config.json").write_text(
        json.dumps({"feature_dim": 256}), encoding="utf-8"
    )

    # 3. Vérifier que le chargement la refuse
    with pytest.raises(ValueError, match="Dimension incompatible"):
        load_category_artifacts(tmp_path, device=torch.device("cpu"))


def test_save_non_2d_memory_raises(tmp_path: Path) -> None:
    """Un tenseur à 1 dimension est refusé à l'enregistrement.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    memory_1d = torch.randn(384)
    config = {"feature_dim": 384}

    with pytest.raises(ValueError, match="2 dimensions"):
        save_category_artifacts(tmp_path, memory_1d, config)

    # La validation a lieu avant toute écriture : aucun artefact à moitié valide.
    assert not (tmp_path / "memory.pt").exists()
    assert not (tmp_path / "config.json").exists()


def test_save_invalid_feature_dim_raises(tmp_path: Path) -> None:
    """Une config sans feature_dim ou avec une mauvaise valeur est refusée à l'enregistrement.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    memory = torch.randn(8, 384)

    with pytest.raises(ValueError, match="feature_dim"):
        save_category_artifacts(tmp_path, memory, {"feature_dim": 256})

    with pytest.raises(ValueError, match="feature_dim"):
        save_category_artifacts(tmp_path, memory, {})

    # La validation a lieu avant toute écriture : aucun artefact à moitié valide.
    assert not (tmp_path / "memory.pt").exists()
    assert not (tmp_path / "config.json").exists()


def test_save_view_stores_only_the_view(tmp_path: Path) -> None:
    """Une vue d'une grande banque produit un fichier de la taille de la vue.

    Sans clone(), torch.save écrirait tout le stockage sous la vue : ici,
    1 000 lignes au lieu de 10, soit un fichier 100 fois plus lourd.

    Args:
        tmp_path: Dossier temporaire fourni par pytest.
    """
    big = torch.randn(1000, 384)
    view = big[:10]

    save_category_artifacts(tmp_path, view, {"feature_dim": 384})

    # 10 × 384 float32 = 15 360 octets, plus quelques Ko d'en-tête.
    # La banque entière ferait 1,5 Mo.
    assert (tmp_path / "memory.pt").stat().st_size < 100_000
