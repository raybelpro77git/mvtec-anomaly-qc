"""Mesure la stabilité du seuil optimal par bootstrap sur la validation.

Le modèle et la banque de patchs restent fixes : seule la validation est
rééchantillonnée avec remise de façon stratifiée. Ce script permet de savoir
si l'instabilité du seuil vient de l'échantillon de validation lui-même ou de
la réduction de la banque.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anomaly_qc.evaluation.threshold import (
    bootstrap_thresholds,
    cost_optimal_threshold,
    error_rates,
)
from anomaly_qc.models.patchcore import PatchFeatureExtractor, score_images
from anomaly_qc.tracking import git_info
from anomaly_qc.training.patchcore_pipeline import (
    build_category_memory,
    make_eval_loader,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATEGORIES = ["carpet", "hazelnut", "screw"]


def parse_args() -> argparse.Namespace:
    """Parse les arguments en ligne de commande.

    Returns:
        Les arguments analysés (catégories, chemins, ratios, coûts, tirages et
        fichier de sortie).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Évalue la stabilité du seuil optimal par bootstrap stratifié "
            "pour différents ratios de coreset."
        )
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="Catégories MVTec à évaluer (ex. carpet hazelnut screw).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "data" / "mvtec_ad",
        help="Dossier racine du jeu de données MVTec AD.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=REPO_ROOT / "splits",
        help="Dossier contenant les fichiers de découpage (production.json).",
    )
    parser.add_argument(
        "--coreset-ratios",
        nargs="+",
        type=float,
        default=[0.1, 0.05],
        help="Ratios de sous-échantillonnage de la banque (défaut : %(default)s).",
    )
    parser.add_argument(
        "--prevalence",
        type=float,
        default=0.01,
        help="Prévalence attendue des défauts en production (défaut : %(default)s).",
    )
    parser.add_argument(
        "--cost-ratio",
        type=float,
        default=50.0,
        help="Coût d'un défaut raté / d'une fausse alarme (défaut : %(default)s).",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=1000,
        help="Nombre de tirages bootstrap par configuration (défaut : %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "threshold_stability.csv",
        help="Fichier CSV où écrire les résultats.",
    )
    return parser.parse_args()


def evaluate_configuration(
    category: str,
    coreset_ratio: float,
    extractor: PatchFeatureExtractor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    """Évalue la stabilité du seuil optimal pour une catégorie et un ratio donnés.

    Construit la banque de patchs avec le ratio demandé, calcule les scores sur
    la validation, puis rééchantillonne cette validation par bootstrap pour
    mesurer la dispersion des seuils et la part de la stratégie « zéro fausse
    alarme ».

    Args:
        category: Nom de la catégorie MVTec à évaluer.
        coreset_ratio: Proportion de patchs conservés dans la banque.
        extractor: Extracteur de features déjà chargé sur ``device``.
        device: Périphérique d'exécution PyTorch.
        args: Arguments du script (chemins, coûts, nombre de tirages).

    Returns:
        Une ligne de résultats prête à écrire en CSV.
    """
    prod_path = args.splits_dir / category / "production.json"
    memory, _ = build_category_memory(
        args.root,
        prod_path,
        extractor,
        device,
        ratio=coreset_ratio,
    )
    _, loader = make_eval_loader(
        args.root,
        prod_path,
        ["val_normal", "val_defect"],
        device,
        batch_size=32,
        num_workers=4,
    )

    raw_scores, raw_labels = score_images(extractor, memory, loader, device)
    scores = np.asarray(raw_scores, dtype=float)
    labels = np.asarray(raw_labels)

    threshold_full, _ = cost_optimal_threshold(
        scores,
        labels,
        prevalence=args.prevalence,
        cost_ratio=args.cost_ratio,
    )
    fnr_full, fpr_full = error_rates(scores, labels, threshold_full)

    thresholds = bootstrap_thresholds(
        scores,
        labels,
        prevalence=args.prevalence,
        cost_ratio=args.cost_ratio,
        n_resamples=args.n_resamples,
    )

    # On évalue chaque seuil tiré sur la vraie validation pour comparer tous
    # les tirages sur une même base (part de la stratégie zéro fausse alarme).
    fprs = np.array([error_rates(scores, labels, t)[1] for t in thresholds])
    share_zero_fpr = float((fprs == 0.0).mean())

    p5, p50, p95 = np.percentile(thresholds, [5, 50, 95])

    return {
        "category": category,
        "coreset_ratio": coreset_ratio,
        "n_val_normal": int((labels == 0).sum()),
        "n_val_defect": int((labels == 1).sum()),
        "threshold_full": round(float(threshold_full), 4),
        "fnr_full": round(float(fnr_full), 4),
        "fpr_full": round(float(fpr_full), 4),
        "threshold_p5": round(float(p5), 4),
        "threshold_p50": round(float(p50), 4),
        "threshold_p95": round(float(p95), 4),
        "share_zero_fpr": round(share_zero_fpr, 4),
    }


def main() -> None:
    """Point d'entrée du script d'analyse de stabilité du seuil."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchFeatureExtractor().to(device)
    meta = git_info()

    rows: list[dict[str, float | int | str]] = []
    for category in args.categories:
        for ratio in args.coreset_ratios:
            row = evaluate_configuration(category, ratio, extractor, device, args)
            row["git_commit"] = meta["commit"]
            row["git_dirty"] = bool(meta["dirty"])
            rows.append(row)
            print(
                f"{category} | ratio {ratio:.2f} | "
                f"seuil {row['threshold_full']:.4f} | "
                f"p5–p95 {row['threshold_p5']:.2f}–{row['threshold_p95']:.2f} | "
                f"zéro FA {row['share_zero_fpr'] * 100:.0f} %"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nRésultats écrits dans : {args.out}")


if __name__ == "__main__":
    main()
