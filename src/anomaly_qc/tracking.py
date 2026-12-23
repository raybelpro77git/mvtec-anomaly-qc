"""Traçabilité des expériences : empreintes des données, version du code, MLflow."""

import hashlib
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from torch import nn


def file_sha256(path: str | Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier.

    Enregistrée dans chaque run MLflow, l'empreinte du JSON de split prouve
    sur quelles images le modèle a été entraîné : la moindre modification du
    fichier donne une empreinte complètement différente.

    Le fichier est lu en octets et non en texte : l'empreinte reflète ainsi
    le fichier exactement tel qu'il est sur le disque, sans conversion des
    fins de ligne. Il est lu en entier en mémoire, ce qui convient aux
    fichiers de split (quelques Ko), pas à des fichiers de plusieurs Go.

    Args:
        path: Le chemin du fichier.

    Returns:
        L'empreinte en hexadécimal : 64 caractères de 0-9 et a-f.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_git(*args: str, repo_dir: str | Path | None = None) -> str:
    """Lance une commande git dans le dépôt du projet et renvoie sa sortie.

    Par défaut, cwd = le dossier de ce fichier : git remonte les dossiers
    parents jusqu'au dépôt, quel que soit le dossier depuis lequel le script
    est lancé.

    Args:
        *args: Arguments passés à la commande git.
        repo_dir: Dossier dans lequel lancer git ; par défaut, celui de ce
            fichier, pour trouver le dépôt du projet. Les tests passent un
            dépôt temporaire.
    """
    return subprocess.run(
        ["git", *args],
        cwd=repo_dir if repo_dir is not None else Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def git_info(repo_dir: str | Path | None = None) -> dict[str, str | bool]:
    """Renvoie la version du code : le commit actuel et l'état du dépôt.

    Enregistré dans chaque run MLflow, le commit permet de retrouver le code
    exact de l'entraînement avec git checkout. Mais si des fichiers suivis
    ont été modifiés sans être commités, le code exécuté n'est pas celui du
    commit : "dirty" le signale. Les fichiers exclus de git, comme les
    scratch_*.py, ne comptent pas.

    Args:
        repo_dir: Dossier dans lequel lancer git ; par défaut, celui de ce
            fichier, pour trouver le dépôt du projet. Les tests passent un
            dépôt temporaire.

    Returns:
        Un dictionnaire avec :
        - "commit" : l'empreinte complète du commit (40 caractères) ;
        - "dirty" : True si des fichiers suivis ont des modifications
          non commitées.

    Raises:
        subprocess.CalledProcessError: Si git échoue, par exemple hors d'un
            dépôt git.
    """
    commit = _run_git("rev-parse", "HEAD", repo_dir=repo_dir)
    # --untracked-files=no : seuls les fichiers suivis comptent. Une figure ou
    # un fichier nouveau ne change pas le code qui a tourné.
    dirty = bool(
        _run_git("status", "--porcelain", "--untracked-files=no", repo_dir=repo_dir)
    )

    return {"commit": commit, "dirty": dirty}


def log_training_run(
    result: dict[str, Any],
    *,
    params: dict[str, Any],
    tags: dict[str, Any],
) -> None:
    """Enregistre un entraînement dans le run MLflow en cours.

    Le run doit être ouvert par l'appelant (with mlflow.start_run(...)) :
    les fonctions mlflow.log_* écrivent dans le run actif. params et tags sont
    nommés : ils ont le même type, et les inverser passerait sans erreur.
    MLflow stocke params et tags en texte : True devient "True".

    Args:
        result: Le dictionnaire renvoyé par train_fold (ou fit) : history,
            best_epoch, best_val_auroc, best_val_loss, epochs_run.
        params: Les réglages choisis avant l'entraînement (lr, epochs, seed…).
        tags: Les étiquettes pour filtrer et tracer les runs (category,
            held_out, split_sha256, git_commit, git_dirty…).
    """
    mlflow.log_params(params)
    mlflow.set_tags(tags)

    # Une entrée par époque : toutes ses métriques sauf le numéro, qui sert
    # de step. Une métrique ajoutée un jour à l'historique de fit sera
    # enregistrée sans modifier cette fonction.
    for entry in result["history"]:
        metrics = {key: value for key, value in entry.items() if key != "epoch"}
        mlflow.log_metrics(metrics, step=entry["epoch"])

    # Métriques de résumé, sans step : celles du modèle réellement gardé. La
    # dernière valeur de val_auroc serait celle de la dernière époque, pas
    # forcément de la meilleure.
    mlflow.log_metrics(
        {
            "best_epoch": result["best_epoch"],
            "best_val_auroc": result["best_val_auroc"],
            "best_val_loss": result["best_val_loss"],
            "epochs_run": result["epochs_run"],
        }
    )


def log_predictions(predictions: list[dict[str, Any]]) -> None:
    """Enregistre les prédictions de test dans le run MLflow en cours.

    Une ligne par image (set, path, label, score), dans le fichier
    test_predictions.csv attaché au run. Les intervalles de confiance par
    bootstrap et le choix du seuil (V3) se calculent à partir de ce fichier,
    sans réentraîner.

    Args:
        predictions: La liste renvoyée par evaluate_fold, une ligne par image.
    """
    # log_artifact copie un fichier déjà sur le disque : on l'écrit dans un
    # dossier temporaire, supprimé à la sortie du with, une fois que MLflow a
    # fait sa propre copie.
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "test_predictions.csv"
        pd.DataFrame(predictions).to_csv(path, index=False)
        mlflow.log_artifact(path)


def log_model_weights(model: nn.Module) -> None:
    """Enregistre les poids du modèle dans le run MLflow en cours.

    Seul le state_dict est sauvegardé (model_state_dict.pt), pas le modèle
    entier : torch.save(model) enregistrerait la classe Python elle-même, et
    le fichier ne se rechargerait qu'avec exactement le même code. Pour
    recharger : build_classifier(), puis model.load_state_dict(torch.load(
    path, map_location="cpu")). map_location="cpu" permet de recharger sur
    une machine sans GPU des poids sauvegardés depuis le GPU.

    Args:
        model: Le modèle entraîné, avec les poids de sa meilleure époque.
    """
    # Même principe que log_predictions : un fichier temporaire, que MLflow
    # copie dans les artefacts du run.
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "model_state_dict.pt"
        torch.save(model.state_dict(), path)
        mlflow.log_artifact(path)


def load_fold_predictions(experiment: str) -> dict[tuple[str, str], list[pd.DataFrame]]:
    """Charge les prédictions de test des runs terminés, groupées par fold.

    Le tracking URI de MLflow doit être défini avant l'appel.

    Args:
        experiment: Nom de l'expérience MLflow, par exemple "v1-classifier".

    Returns:
        Pour chaque fold ``(category, held_out)``, la liste des
        ``test_predictions.csv`` de ses seeds.

    Raises:
        ValueError: Si l'expérience ne contient aucun run terminé.
    """

    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string="attributes.status = 'FINISHED'",
    )

    if runs.empty:
        raise ValueError(f"Aucun run terminé pour l'expérience '{experiment}'.")

    folds: dict[tuple[str, str], list[pd.DataFrame]] = defaultdict(list)

    for _, row in runs.iterrows():
        key = (row["tags.category"], row["tags.held_out"])

        path = mlflow.artifacts.download_artifacts(
            run_id=row["run_id"], artifact_path="test_predictions.csv"
        )
        df = pd.read_csv(path)

        folds[key].append(df)

    return dict(folds)
