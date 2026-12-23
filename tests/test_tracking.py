"""Tests de la traçabilité (tracking.py)."""

import subprocess
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import torch
from torch import nn

from anomaly_qc.tracking import (
    file_sha256,
    git_info,
    log_model_weights,
    log_predictions,
    log_training_run,
)


@pytest.fixture
def mlflow_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Crée une expérience MLflow dans une base et un dossier temporaires.

    Sans artifact_location, MLflow écrirait les artefacts dans le mlruns/ du
    dossier courant, c'est-à-dire dans le vrai dépôt. La base passe par la
    variable d'environnement, que pytest restaure après le test.

    Returns:
        L'identifiant de l'expérience, à passer à mlflow.start_run.
    """
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    artifact_location = (tmp_path / "artifacts").as_uri()
    return mlflow.create_experiment("test", artifact_location=artifact_location)


def test_file_sha256_known_vector(tmp_path: Path) -> None:
    """Vérifie l'empreinte de "abc" contre la valeur de référence de la norme.

    Comparer à une valeur officielle, et non à la sortie actuelle de la
    fonction, prouve que le calcul est juste, pas seulement qu'il est stable.
    Le chemin est aussi passé en str, comme le permet la signature.
    """
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    assert file_sha256(sample) == expected
    assert file_sha256(str(sample)) == expected


def test_git_info_format() -> None:
    """Vérifie la forme du commit et le type de dirty dans le vrai dépôt.

    Le commit change à chaque fois, sa forme non : 40 caractères
    hexadécimaux. Fonctionne aussi dans la CI, qui travaille dans un clone.
    """
    info = git_info()

    # Le type d'abord : sur autre chose qu'une chaîne, len() donnerait une
    # erreur moins claire.
    assert isinstance(info["commit"], str)
    assert len(info["commit"]) == 40
    assert set(info["commit"]) <= set("0123456789abcdef")
    assert isinstance(info["dirty"], bool)


def test_log_training_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que params, tags et métriques se relisent depuis MLflow.

    La base MLflow est temporaire : le vrai mlflow.db n'est jamais touché.
    Elle passe par la variable d'environnement, que pytest restaure après le
    test, et non par set_tracking_uri, un réglage global qui resterait actif
    pour la suite de la session. Les courbes sont relues avec
    get_metric_history : data.metrics ne garde que la dernière valeur.
    """
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")

    history = [
        {"epoch": 1, "train_loss": 0.6, "val_loss": 0.5, "val_auroc": 0.8},
        {"epoch": 2, "train_loss": 0.4, "val_loss": 0.3, "val_auroc": 0.9},
    ]
    result = {
        "history": history,
        "best_epoch": 2,
        "best_val_auroc": 0.9,
        "best_val_loss": 0.3,
        "epochs_run": 2,
    }
    params = {"lr": 1e-3, "epochs": 2, "freeze_backbone": True}
    tags = {"category": "bottle", "git_dirty": False}

    with mlflow.start_run() as run:
        log_training_run(result, params=params, tags=tags)
    run_id = run.info.run_id

    logged = mlflow.get_run(run_id)

    # MLflow stocke params et tags en texte.
    assert logged.data.params["lr"] == "0.001"
    assert logged.data.params["epochs"] == "2"
    assert logged.data.params["freeze_backbone"] == "True"
    assert logged.data.tags["category"] == "bottle"
    assert logged.data.tags["git_dirty"] == "False"

    # == entre floats est sûr ici : la valeur est stockée telle quelle.
    assert logged.data.metrics["best_epoch"] == 2.0
    assert logged.data.metrics["best_val_auroc"] == 0.9
    assert logged.data.metrics["best_val_loss"] == 0.3
    assert logged.data.metrics["epochs_run"] == 2.0

    auroc_points = mlflow.MlflowClient().get_metric_history(run_id, "val_auroc")
    assert [(m.step, m.value) for m in auroc_points] == [(1, 0.8), (2, 0.9)]


def test_log_predictions(tmp_path: Path, mlflow_experiment: str) -> None:
    """Vérifie que les prédictions enregistrées en CSV se relisent à l'identique.

    Les scores 0,25 et 0,75 s'écrivent exactement en texte, d'où une
    comparaison directe après relecture du CSV.
    """
    predictions = [
        {
            "set": "test_seen",
            "path": "carpet/test/good/000.png",
            "label": 0,
            "score": 0.25,
        },
        {
            "set": "test_unseen",
            "path": "carpet/test/cut/003.png",
            "label": 1,
            "score": 0.75,
        },
    ]

    with mlflow.start_run(experiment_id=mlflow_experiment) as run:
        log_predictions(predictions)
        run_id = run.info.run_id

    downloaded_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="test_predictions.csv",
        dst_path=str(tmp_path / "downloaded"),
    )
    df = pd.read_csv(downloaded_path)

    assert df.to_dict("records") == predictions


def test_log_model_weights(tmp_path: Path, mlflow_experiment: str) -> None:
    """Vérifie que les poids enregistrés se rechargent à l'identique.

    Le modèle de départ et celui qui recharge ont des poids aléatoires
    différents : si le rechargement ne faisait rien, la comparaison finale
    échouerait. Un petit nn.Linear suffit, le mécanisme est le même que
    pour le ResNet.
    """
    model = nn.Linear(4, 2)

    with mlflow.start_run(experiment_id=mlflow_experiment) as run:
        log_model_weights(model)
    run_id = run.info.run_id

    downloaded_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="model_state_dict.pt",
        dst_path=str(tmp_path / "downloaded"),
    )

    reloaded = nn.Linear(4, 2)
    # Garde-fou : sans poids différents au départ, le test ne prouverait rien.
    assert not torch.equal(reloaded.weight, model.weight)

    reloaded.load_state_dict(torch.load(downloaded_path, map_location="cpu"))

    assert reloaded.state_dict().keys() == model.state_dict().keys()
    for key in model.state_dict():
        assert torch.equal(reloaded.state_dict()[key], model.state_dict()[key])


def test_git_info_ignores_untracked_files(tmp_path: Path) -> None:
    """Vérifie que dirty ignore les fichiers non suivis, pas les fichiers suivis.

    Le dépôt git est temporaire : l'état du vrai dépôt n'influence pas le test.
    """

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("config", "commit.gpgsign", "false")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "code.py")
    git("commit", "-m", "init")

    # Le fichier non suivi ne compte pas...
    (tmp_path / "figure.png").write_text("fake", encoding="utf-8")
    assert git_info(tmp_path)["dirty"] is False

    # ... mais un fichier suivi modifié compte : sans ce témoin, une fonction
    # qui renverrait toujours False passerait aussi le test.
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert git_info(tmp_path)["dirty"] is True
