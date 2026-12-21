"""Intervalles de confiance bootstrap des AUROC de la V1, fold par fold.

Lit les test_predictions.csv des runs d'une expérience MLflow, rassemble
les 3 seeds de chaque fold et calcule l'AUROC moyenne de test_seen et de
test_unseen avec son intervalle de confiance à 95 %. Aucun entraînement
n'est relancé.
"""

import argparse
from pathlib import Path

import mlflow
import pandas as pd

from anomaly_qc.evaluation.bootstrap import bootstrap_auroc, stack_seed_predictions
from anomaly_qc.tracking import load_fold_predictions

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=(
            "Calcule les AUROC moyennes et leurs intervalles de confiance "
            "bootstrap à 95 % à partir d'une expérience MLflow."
        )
    )
    parser.add_argument(
        "--experiment",
        default="v1-classifier",
        help="Nom de l'expérience MLflow.",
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
            "Chemin du CSV de sortie. Par défaut : reports/bootstrap_<experiment>.csv."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Calcule les intervalles de chaque fold et les enregistre en CSV."""
    args = parse_args()

    output_path = (
        args.output
        if args.output is not None
        else REPO_ROOT / "reports" / f"bootstrap_{args.experiment}.csv"
    )

    tracking_uri = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)

    folds = load_fold_predictions(args.experiment)
    rows = []
    for (category, held_out), predictions in sorted(folds.items()):
        for set_name in ("test_seen", "test_unseen"):
            labels, scores = stack_seed_predictions(predictions, set_name)
            result = bootstrap_auroc(labels, scores, n_resamples=args.n_resamples)

            rows.append(
                {
                    "category": category,
                    "held_out": held_out,
                    "set": set_name,
                    "n_seeds": len(predictions),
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
