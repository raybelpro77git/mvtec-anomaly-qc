"""Construit et sauvegarde les artefacts de déploiement pour chaque catégorie.

Les taux d'erreur affichés (FNR, FPR) et le coût sont mesurés sur l'ensemble
de validation utilisé pour choisir le seuil : ils sont donc optimistes.
La performance attendue en production est celle mesurée sur les folds de la V3,
avec un coreset à 5 % (évaluation V4, expérience v4-coreset-0.05).
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from anomaly_qc.deployment.artifacts import save_category_artifacts
from anomaly_qc.evaluation.threshold import cost_optimal_threshold, error_rates
from anomaly_qc.models.patchcore import PatchFeatureExtractor, localize_images
from anomaly_qc.tracking import file_sha256, git_info
from anomaly_qc.training.patchcore_pipeline import (
    build_category_memory,
    make_eval_loader,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATEGORIES = ["carpet", "hazelnut", "screw"]
# Description du modèle pour config.json : elle doit correspondre à PatchFeatureExtractor.
BACKBONE = "resnet18"
WEIGHTS = "IMAGENET1K_V1"
LAYERS = ["layer2", "layer3"]

IMAGE_SIZE = 224
HEATMAP_SIGMA = 4.0


def parse_args() -> argparse.Namespace:
    """Parse les arguments en ligne de commande.

    Returns:
        Les options, dont root, splits_dir et out_dir (Path),
        categories (liste), coreset_ratio, prevalence et cost_ratio (float).
    """
    parser = argparse.ArgumentParser(
        description="Construit les artefacts de déploiement (memory.pt et config.json)."
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="Catégories à traiter (par défaut : les 3 catégories du projet).",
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
        help="Dossier contenant production.json pour chaque catégorie.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts",
        help="Dossier de sortie des artefacts (défaut : artifacts).",
    )
    # Les valeurs par défaut doivent rester identiques à celles de l'évaluation
    # citée (V3, et V4 pour le coreset à 5 % : expérience v4-coreset-0.05) :
    # c'est ce qui rend les performances mesurées valables pour le modèle déployé.
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=0.05,
        help="Ratio de sous-échantillonnage coreset (défaut : %(default)s).",
    )
    parser.add_argument(
        "--prevalence",
        type=float,
        default=0.01,
        help="Prévalence attendue des défauts (défaut : %(default)s).",
    )
    parser.add_argument(
        "--cost-ratio",
        type=float,
        default=50.0,
        help="Rapport de coût faux négatif / faux positif (défaut : %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    """Exécute la construction des artefacts pour les catégories demandées."""
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchFeatureExtractor().to(device)

    git_meta = git_info()
    print(f"Commit git : {git_meta['commit'][:8]}")
    if git_meta["dirty"]:
        print(
            "[ATTENTION] Les artefacts ne seront pas rattachés à un commit exact "
            "(dirty=True). Commitez d'abord pour une construction traçable."
        )
    created_at = datetime.now(UTC).isoformat()
    summaries: list[str] = []

    for category in args.categories:
        prod_path = args.splits_dir / category / "production.json"
        if not prod_path.is_file():
            raise FileNotFoundError(
                f"Split introuvable : {prod_path}. Lancez make_splits.py pour le générer."
            )

        memory, info = build_category_memory(
            args.root,
            prod_path,
            extractor,
            device,
            ratio=args.coreset_ratio,
        )

        samples, loader = make_eval_loader(
            args.root,
            prod_path,
            ["val_normal", "val_defect"],
            device,
            batch_size=32,
            num_workers=4,
        )

        heatmaps, scores, labels = localize_images(
            extractor,
            memory,
            loader,
            device,
            size=IMAGE_SIZE,
            sigma=HEATMAP_SIGMA,
        )

        scores_arr = np.asarray(scores)
        labels_arr = np.asarray(labels)

        threshold, val_cost = cost_optimal_threshold(
            scores_arr,
            labels_arr,
            prevalence=args.prevalence,
            cost_ratio=args.cost_ratio,
        )

        val_fnr, val_fpr = error_rates(scores_arr, labels_arr, threshold)

        # Échelle de couleur fixe pour la démo : sans elle, chaque image serait
        # normalisée sur sa propre plage et une pièce saine semblerait aussi « chaude »
        # qu'une pièce défectueuse.
        heatmaps_arr = np.asarray(heatmaps)
        normal_mask = labels_arr == 0
        heatmap_vmin = float(np.median(heatmaps_arr[normal_mask]))
        heatmap_vmax = float(np.max(heatmaps_arr))

        n_val_normal = int(np.sum(normal_mask))
        n_val_defect = int(np.sum(~normal_mask))

        # Le FPR global mélange deux sources : les pièces de train/good, proches
        # de la banque, ont des scores bas et tirent le FPR vers le bas. Les
        # pièces de test/good sont prises dans les mêmes conditions que les
        # défauts : leur FPR est le plus proche de la production.
        from_test_good = np.array(["/test/good/" in path for path, _ in samples])
        test_good_scores = scores_arr[normal_mask & from_test_good]
        n_val_test_good = len(test_good_scores)
        val_fpr_test_good = float(np.mean(test_good_scores >= threshold))

        config = {
            # Modèle
            "category": category,
            "backbone": BACKBONE,
            "weights": WEIGHTS,
            "layers": LAYERS,
            "feature_dim": int(memory.shape[1]),
            "image_size": IMAGE_SIZE,
            "heatmap_sigma": HEATMAP_SIGMA,
            # Banque
            "coreset_ratio": float(args.coreset_ratio),
            "bank_size": int(info["bank_size"]),
            "coreset_size": int(info["coreset_size"]),
            "coverage_radius": float(info["coverage_radius"]),
            # Décision
            "threshold": float(threshold),
            "prevalence": float(args.prevalence),
            "cost_ratio": float(args.cost_ratio),
            "val_cost": float(val_cost),
            "val_fnr": float(val_fnr),
            "val_fpr": float(val_fpr),
            "n_val_normal": n_val_normal,
            "n_val_defect": n_val_defect,
            "val_fpr_test_good": val_fpr_test_good,
            "n_val_test_good": n_val_test_good,
            # Affichage
            "heatmap_vmin": heatmap_vmin,
            "heatmap_vmax": heatmap_vmax,
            # Traçabilité
            "split_sha256": file_sha256(prod_path),
            "git_commit": git_meta["commit"],
            "git_dirty": bool(git_meta["dirty"]),
            "created_at": created_at,
        }

        cat_out_dir = args.out_dir / category
        save_category_artifacts(cat_out_dir, memory, config)

        memory_mb = (cat_out_dir / "memory.pt").stat().st_size / 1_000_000
        summaries.append(
            f"{category:<12} | seuil={threshold:.4f} | "
            f"val_FNR={val_fnr:.3f} | val_FPR={val_fpr:.3f} | "
            f"val_FPR_test_good={val_fpr_test_good:.3f} (n={n_val_test_good}) | "
            f"memory.pt={memory_mb:.2f} Mo"
        )

    print("\nArtefacts construits :")
    for line in summaries:
        print(f"  {line}")


if __name__ == "__main__":
    main()
