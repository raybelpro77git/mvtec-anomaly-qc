"""Seuil de décision de la V3 : choisi au coût sur la validation, mesuré sur le test.

Pour chaque fold, le seuil sur le score image est choisi sur val_normal et
val_defect, qui ne contiennent jamais le type de défaut retiré. Il est ensuite
appliqué aux scores de test déjà enregistrés par evaluate_v3.py, pour mesurer
les taux d'erreur sur test_seen et test_unseen. Une grille de prévalences et de
rapports de coût montre la sensibilité du seuil à ces hypothèses métier.
"""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from anomaly_qc.evaluation.threshold import (
    cost_optimal_threshold,
    error_rates,
    expected_cost,
)
from anomaly_qc.models.patchcore import PatchFeatureExtractor, score_images
from anomaly_qc.tracking import file_sha256, git_info, load_fold_predictions
from anomaly_qc.training.patchcore_pipeline import (
    build_category_memory,
    make_eval_loader,
    plan_folds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PREVALENCES = (0.005, 0.01, 0.05)
COST_RATIOS = (10.0, 50.0, 200.0)
MAIN_PREVALENCE = 0.01  # hypothèse principale, fixée au début de la V3
MAIN_COST_RATIO = 50.0


def score_validation(
    root: Path,
    split_path: Path,
    extractor: PatchFeatureExtractor,
    memory: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Note les images de validation d'un fold avec le coreset de sa catégorie.

    Le seuil est choisi sur ces scores, jamais sur ceux du test : sinon, les
    taux d'erreur annoncés seraient trop optimistes. val_defect ne contient
    jamais le type de défaut retiré du fold, donc le seuil est choisi sans
    connaître le défaut mesuré dans test_unseen, comme en production.

    Args:
        root: Dossier racine de MVTec AD.
        split_path: Fichier du fold.
        extractor: Extracteur déjà placé sur ``device``.
        memory: Coreset de la catégorie, déjà placé sur ``device``.
        device: Appareil de calcul.

    Returns:
        Les scores et les étiquettes de val_normal puis val_defect.
    """
    _, loader = make_eval_loader(
        root,
        split_path,
        ["val_normal", "val_defect"],
        device,
        batch_size=32,
        num_workers=4,
    )
    scores, labels = score_images(extractor, memory, loader, device)

    return np.array(scores), np.array(labels)


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Choisit et évalue le seuil de décision PatchCore V3 par fold."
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
        "--coreset-ratio",
        type=float,
        default=0.1,
        help="Part de la banque de mémoire gardée dans le coreset (défaut : 0.1).",
    )
    parser.add_argument(
        "--predictions-experiment",
        default="v3-localisation-8n",
        help="Expérience MLflow où lire les scores de test.",
    )
    parser.add_argument(
        "--experiment",
        default="v3-threshold",
        help="Expérience MLflow où enregistrer les résultats du seuil.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "threshold_v3.csv",
        help="Chemin du CSV de sensibilité en sortie.",
    )
    return parser.parse_args()


def main() -> None:
    """Calcule les seuils sur la validation, les évalue sur le test et exporte les résultats."""
    args = parse_args()

    # 1. MLflow et lecture des scores de test existants
    tracking_uri = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    predictions = load_fold_predictions(args.predictions_experiment)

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

    # 2. Extracteur et plan des folds
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchFeatureExtractor().to(device)
    folds_by_category = plan_folds(args.splits_dir, args.categories)

    rows: list[dict[str, object]] = []

    print(
        f"{'Catégorie':<14} | {'Fold':<16} | {'Seuil':>7} | "
        f"{'seen FNR':>8} | {'seen FPR':>8} | {'unseen FNR':>10} | {'unseen FPR':>10}"
    )
    print("-" * 92)

    # 3. Une banque de mémoire par catégorie
    for category, fold_paths in folds_by_category.items():
        memory, _ = build_category_memory(
            args.root, fold_paths[0], extractor, device, ratio=args.coreset_ratio
        )

        # 4. Boucle sur chaque fold
        for fold_path in fold_paths:
            held_out = fold_path.stem.removeprefix("fold_")
            if (category, held_out) not in predictions:
                raise KeyError(
                    f"Prédictions introuvables pour {category}/{held_out} "
                    f"dans l'expérience MLflow '{args.predictions_experiment}'."
                )
            fold_tables = predictions[(category, held_out)]
            if len(fold_tables) != 1:
                raise ValueError(
                    f"Attendu exactement 1 table de prédictions pour "
                    f"{category}/{held_out}, trouvé {len(fold_tables)}."
                )
            test_df = fold_tables[0]

            val_scores, val_labels = score_validation(
                args.root, fold_path, extractor, memory, device
            )

            # Grille de sensibilité
            main_seen: dict[str, object] | None = None
            main_unseen: dict[str, object] | None = None

            for prevalence in PREVALENCES:
                for cost_ratio in COST_RATIOS:
                    threshold, val_cost = cost_optimal_threshold(
                        val_scores,
                        val_labels,
                        prevalence=prevalence,
                        cost_ratio=cost_ratio,
                    )
                    for set_name in ("test_seen", "test_unseen"):
                        sub = test_df[test_df["set"] == set_name]
                        fnr, fpr = error_rates(sub["score"], sub["label"], threshold)
                        test_cost = expected_cost(
                            sub["score"],
                            sub["label"],
                            threshold,
                            prevalence=prevalence,
                            cost_ratio=cost_ratio,
                        )
                        row = {
                            "category": category,
                            "held_out": held_out,
                            "prevalence": prevalence,
                            "cost_ratio": cost_ratio,
                            "threshold": threshold,
                            "val_cost": val_cost,
                            "set": set_name,
                            "fnr": fnr,
                            "fpr": fpr,
                            "test_cost": test_cost,
                        }
                        rows.append(row)

                        if (
                            prevalence == MAIN_PREVALENCE
                            and cost_ratio == MAIN_COST_RATIO
                        ):
                            if set_name == "test_seen":
                                main_seen = row
                            else:
                                main_unseen = row

            assert main_seen is not None and main_unseen is not None

            # Run MLflow pour l'hypothèse principale
            with mlflow.start_run(run_name=f"{category}-{fold_path.stem}"):
                mlflow.log_params(
                    {
                        "prevalence": MAIN_PREVALENCE,
                        "cost_ratio": MAIN_COST_RATIO,
                    }
                )
                mlflow.log_metrics(
                    {
                        "threshold": float(main_seen["threshold"]),
                        "val_cost": float(main_seen["val_cost"]),
                        "test_seen_fnr": float(main_seen["fnr"]),
                        "test_seen_fpr": float(main_seen["fpr"]),
                        "test_unseen_fnr": float(main_unseen["fnr"]),
                        "test_unseen_fpr": float(main_unseen["fpr"]),
                    }
                )
                mlflow.set_tags(
                    {
                        "category": category,
                        "held_out": held_out,
                        "split_sha256": file_sha256(fold_path),
                        "git_commit": git["commit"],
                        "git_dirty": git["dirty"],
                    }
                )

            print(
                f"{category:<14} | {held_out:<16} | {main_seen['threshold']:>7.3f} | "
                f"{main_seen['fnr']:>8.3f} | {main_seen['fpr']:>8.3f} | "
                f"{main_unseen['fnr']:>10.3f} | {main_unseen['fpr']:>10.3f}"
            )

    # 5. Export CSV et moyennes sur l'ensemble des folds
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    main_df = df[
        (df["prevalence"] == MAIN_PREVALENCE) & (df["cost_ratio"] == MAIN_COST_RATIO)
    ]
    seen_df = main_df[main_df["set"] == "test_seen"]
    unseen_df = main_df[main_df["set"] == "test_unseen"]

    print("-" * 92)
    print(
        f"Moyenne (p={MAIN_PREVALENCE}, rapport={MAIN_COST_RATIO}) — "
        f"test_seen : FNR={seen_df['fnr'].mean():.3f}, FPR={seen_df['fpr'].mean():.3f} | "
        f"test_unseen : FNR={unseen_df['fnr'].mean():.3f}, FPR={unseen_df['fpr'].mean():.3f}"
    )
    print(f"CSV enregistré dans : {args.out}")


if __name__ == "__main__":
    main()
