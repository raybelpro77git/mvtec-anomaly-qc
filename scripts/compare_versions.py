"""Compare deux versions fold par fold, par un bootstrap apparié de l'AUROC.

Pour chaque fold et chaque ensemble de test, les prédictions des deux
expériences sont alignées image par image, puis le même tirage est appliqué
aux deux. L'intervalle porte sur la différence B − A : s'il ne contient pas 0,
l'écart ne s'explique pas par le hasard de l'échantillon de test.
"""

import argparse
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from anomaly_qc.evaluation.bootstrap import (
    bootstrap_auroc_difference,
    stack_seed_predictions,
)
from anomaly_qc.tracking import load_fold_predictions

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare deux expériences MLflow par bootstrap apparié sur l'AUROC "
            "(B - A) et enregistre les résultats en CSV."
        )
    )
    parser.add_argument(
        "--experiment-a",
        default="v1-classifier",
        help="Nom de l'expérience de référence (défaut : v1-classifier).",
    )
    parser.add_argument(
        "--experiment-b",
        default="v2-patchcore",
        help="Nom de l'expérience comparée (défaut : v2-patchcore).",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=1000,
        help="Nombre de tirages bootstrap.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Chemin du CSV de sortie. Par défaut : "
            "reports/bootstrap_diff_<experiment-a>_vs_<experiment-b>.csv."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Calcule la différence d'AUROC de chaque fold et l'enregistre en CSV."""
    args = parse_args()

    output_path = (
        args.output
        if args.output is not None
        else REPO_ROOT
        / "reports"
        / f"bootstrap_diff_{args.experiment_a}_vs_{args.experiment_b}.csv"
    )

    tracking_uri = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)

    folds_a = load_fold_predictions(args.experiment_a)
    folds_b = load_fold_predictions(args.experiment_b)

    if set(folds_a) != set(folds_b):
        raise ValueError(
            f"Les expériences n'ont pas les mêmes folds : {set(folds_a) ^ set(folds_b)}"
        )

    rows: list[dict[str, Any]] = []

    for key in sorted(folds_a):
        category, held_out = key
        n_a = len(folds_a[key])
        for set_name in ("test_seen", "test_unseen"):
            labels, scores = stack_seed_predictions(
                folds_a[key] + folds_b[key], set_name
            )

            result = bootstrap_auroc_difference(
                labels=labels,
                scores_a=scores[:n_a],
                scores_b=scores[n_a:],
                n_resamples=args.n_resamples,
            )

            rows.append(
                {
                    "category": category,
                    "held_out": held_out,
                    "set": set_name,
                    "n_seeds_a": n_a,
                    "n_seeds_b": len(folds_b[key]),
                    **result,
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(df.round(3).to_string(index=False))
    print(f"\nRésultats enregistrés dans : {output_path}")


if __name__ == "__main__":
    main()
