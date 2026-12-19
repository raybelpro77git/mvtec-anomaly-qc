"""Entraîne le classifieur de la V1 sur tous les folds, avec plusieurs seeds.

Script mince : il lit les options, prépare la liste des runs, puis s'appuie
sur le paquet anomaly_qc pour l'entraînement et le suivi MLflow.
"""

import argparse
from pathlib import Path

import mlflow
import torch

from anomaly_qc.tracking import (
    file_sha256,
    git_info,
    log_model_weights,
    log_predictions,
    log_training_run,
)
from anomaly_qc.training.pipeline import evaluate_fold, train_fold

# Racine du dépôt, calculée depuis ce fichier et non depuis le dossier du
# terminal : les chemins par défaut et la base MLflow sont les mêmes quel que
# soit l'endroit d'où le script est lancé.
REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=(
            "Entraîne le classifieur de la V1 sur chaque fold et chaque seed, "
            "et enregistre les runs dans MLflow."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "data" / "mvtec_ad",
        help="Dossier racine des images MVTec AD.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=REPO_ROOT / "splits",
        help="Dossier contenant les fichiers JSON des folds.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["carpet", "hazelnut", "screw"],
        help="Catégories à traiter.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Seeds à lancer pour chaque fold.",
    )
    parser.add_argument(
        "--experiment",
        default="v1-classifier",
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Gèle le backbone (ablation) ; penser alors à --lr 1e-3.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Taux d'apprentissage.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Nombre maximal d'époques.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Patience pour l'arrêt anticipé.",
    )
    return parser.parse_args()


def plan_runs(
    splits_dir: str | Path, categories: list[str], seeds: list[int]
) -> list[tuple[str, Path, int]]:
    """Liste les runs à faire : un par fold et par seed.

    Raises:
        ValueError: Si une catégorie demandée n'a aucun fichier de fold, par
            exemple à cause d'une faute de frappe : sans cette vérification,
            elle serait ignorée en silence.
    """
    runs = []
    for category in categories:
        # sorted : un ordre stable, le même à chaque lancement.
        fold_paths = sorted(Path(splits_dir, category).glob("fold_*.json"))
        if not fold_paths:
            raise ValueError(
                f"Aucun fold trouvé pour la catégorie '{category}' dans {splits_dir}."
            )
        for fold_path in fold_paths:
            for seed in seeds:
                runs.append((category, fold_path, seed))
    return runs


def main() -> None:
    """Entraîne, évalue et enregistre dans MLflow chaque run prévu.

    Un run par fold et par seed. La version du code (commit git) est lue une
    seule fois, avant la boucle, et un avertissement s'affiche si des
    fichiers suivis ont des modifications non commitées.
    """
    args = parse_args()

    # Base MLflow à la racine du dépôt, toujours la même.
    tracking_uri = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    # Expérience créée avec un dossier d'artefacts explicite : par défaut,
    # MLflow le place dans mlruns/ du dossier du terminal, et les artefacts
    # (prédictions, poids) atterriraient hors du dépôt selon l'endroit d'où
    # le script est lancé.
    if mlflow.get_experiment_by_name(args.experiment) is None:
        mlflow.create_experiment(
            args.experiment, artifact_location=(REPO_ROOT / "mlruns").as_uri()
        )
    mlflow.set_experiment(args.experiment)
    print(f"Base MLflow : {tracking_uri}")

    git = git_info()
    print(f"Commit git : {git['commit'][:8]}")
    if git["dirty"]:
        print(
            "ATTENTION : des fichiers suivis ont été modifiés sans être commités. "
            "Les runs ne seront pas parfaitement traçables."
        )

    # Un seul dict : passé à train_fold ET enregistré dans MLflow, pour que
    # les params enregistrés soient forcément ceux qui ont servi.
    config = {
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "freeze_backbone": args.freeze_backbone,
    }
    print(f"Configuration : {config}")
    print(f"Expérience MLflow : {args.experiment}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    runs = plan_runs(args.splits_dir, args.categories, args.seeds)

    for i, (category, fold_path, seed) in enumerate(runs, start=1):
        run_name = f"{category}-{fold_path.stem}-seed{seed}"
        with mlflow.start_run(run_name=run_name):
            result = train_fold(
                args.root, fold_path, seed=seed, device=device, **config
            )
            test_scores, predictions = evaluate_fold(
                result["model"], args.root, fold_path, device=device
            )
            log_training_run(
                result,
                params={**config, "seed": seed},
                tags={
                    "category": category,
                    "held_out": fold_path.stem.removeprefix("fold_"),
                    "split_sha256": file_sha256(fold_path),
                    "git_commit": git["commit"],
                    "git_dirty": git["dirty"],
                },
            )
            mlflow.log_metrics(test_scores)
            log_predictions(predictions)
            log_model_weights(result["model"])

        print(
            f"[{i}/{len(runs)}] {category} / {fold_path.stem} / seed {seed} : "
            f"val {result['best_val_auroc']:.3f}, "
            f"seen {test_scores['test_seen_auroc']:.3f}, "
            f"unseen {test_scores['test_unseen_auroc']:.3f}"
        )

    print(f"\n{len(runs)} runs terminés.")


if __name__ == "__main__":
    main()
