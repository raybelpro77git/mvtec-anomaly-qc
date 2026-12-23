"""Évaluation de la localisation des défauts par PatchCore (V3) sur MVTec AD."""

import argparse
from pathlib import Path
from typing import Any

import mlflow
import torch
from sklearn.metrics import roc_auc_score

from anomaly_qc.data.dataset import load_samples
from anomaly_qc.data.masks import load_masks
from anomaly_qc.evaluation.localization import aupro, defect_hit_rate, pixel_auroc
from anomaly_qc.models.patchcore import PatchFeatureExtractor, localize_images
from anomaly_qc.tracking import file_sha256, git_info, log_predictions
from anomaly_qc.training.patchcore_pipeline import (
    build_category_memory,
    make_eval_loader,
    plan_folds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HEATMAP_SIZE = 224  # taille des images du modèle, donc des masques
BLUR_SIGMA = 4.0  # valeur de l'article de PatchCore, fixée d'avance


def evaluate_fold_localization(
    root: Path,
    split_path: Path,
    extractor: PatchFeatureExtractor,
    memory: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Évalue la détection et la localisation des défauts sur les tests d'un fold.

    Pour test_seen et test_unseen, les cartes de chaleur sont comparées aux
    masques. L'AUROC image doit retomber exactement sur celui de la V2,
    puisque les scores sont calculés de la même façon. Les prédictions ont
    le format de la V2, pour être comparées avec les mêmes outils.

    Args:
        root: Dossier racine de MVTec AD.
        split_path: Fichier du fold à évaluer.
        extractor: Extracteur déjà placé sur ``device``.
        memory: Coreset de la catégorie, déjà placé sur ``device``.
        device: Appareil de calcul.
        batch_size: Nombre d'images par batch.
        num_workers: Processus de chargement des images.

    Returns:
        Les métriques de chaque ensemble (``auroc``, ``pixel_auroc``,
        ``aupro_30``, ``aupro_05`` et ``hit_05``, préfixées par le nom de
        l'ensemble), et une ligne de prédiction par image, avec ``set``,
        ``path``, ``label`` et ``score``.
    """
    metrics: dict[str, float] = {}
    predictions: list[dict[str, Any]] = []

    for set_name in ("test_seen", "test_unseen"):
        samples, loader = make_eval_loader(
            root,
            split_path,
            [set_name],
            device,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        heatmaps, scores, labels = localize_images(
            extractor, memory, loader, device, size=HEATMAP_SIZE, sigma=BLUR_SIGMA
        )

        masks = load_masks(root, samples, size=HEATMAP_SIZE)

        metrics[f"{set_name}_auroc"] = float(roc_auc_score(labels, scores))
        metrics[f"{set_name}_pixel_auroc"] = pixel_auroc(heatmaps, masks)
        metrics[f"{set_name}_aupro_30"] = aupro(heatmaps, masks, max_fpr=0.3)
        metrics[f"{set_name}_aupro_05"] = aupro(heatmaps, masks, max_fpr=0.05)
        metrics[f"{set_name}_hit_05"] = defect_hit_rate(heatmaps, masks, max_fpr=0.05)

        # strict=True : une différence de longueur entre les samples et les
        # scores lèverait une erreur au lieu de décaler les lignes en silence.
        for (path, _), label, score in zip(samples, labels, scores, strict=True):
            predictions.append(
                {
                    "set": set_name,
                    "path": path,
                    "label": label,
                    "score": score,
                }
            )

    return metrics, predictions


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=(
            "Évaluation de la localisation des défauts par PatchCore (V3) sur MVTec AD."
        )
    )
    parser.add_argument(
        "--experiment",
        default="v3-localisation-8n",
        help="Nom de l'expérience MLflow (défaut : v3-localisation-8n).",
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
        "--coreset-ratio",
        type=float,
        default=0.1,
        help="Part de la banque de mémoire gardée dans le coreset (défaut : 0.1).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["carpet", "hazelnut", "screw"],
        help="Catégories à traiter.",
    )

    return parser.parse_args()


def main() -> None:
    """Évalue la localisation de PatchCore sur chaque fold et enregistre les runs.

    La banque et le coreset sont construits une seule fois par catégorie,
    comme en V2. Un run MLflow par fold, avec les mêmes tags que la V1 et la
    V2 : les prédictions se comparent ainsi avec compare_versions.py.
    """
    args = parse_args()
    tracking_uri = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)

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

    config = {
        "coreset_ratio": args.coreset_ratio,
        "backbone": "resnet18",
        "layers": "layer2+layer3",
        "heatmap_size": HEATMAP_SIZE,
        "blur_sigma": BLUR_SIGMA,
        "region_connectivity": 8,
    }
    print(f"Configuration : {config}")
    print(f"Expérience MLflow : {args.experiment}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    extractor = PatchFeatureExtractor().to(device)
    folds_by_category = plan_folds(args.splits_dir, args.categories)
    n_runs = sum(len(folds) for folds in folds_by_category.values())

    i = 0
    for category, fold_paths in folds_by_category.items():
        reference = load_samples(fold_paths[0], ["train_normal"])
        for fold_path in fold_paths[1:]:
            if load_samples(fold_path, ["train_normal"]) != reference:
                raise ValueError(
                    f"train_normal diffère entre {fold_paths[0].name} et {fold_path.name}."
                )

        memory, info = build_category_memory(
            args.root, fold_paths[0], extractor, device, ratio=args.coreset_ratio
        )
        print(
            f"{category} : banque {int(info['bank_size'])} patchs, "
            f"coreset {int(info['coreset_size'])}, "
            f"rayon de couverture {info['coverage_radius']:.3f}"
        )
        for fold_path in fold_paths:
            i += 1
            with mlflow.start_run(run_name=f"{category}-{fold_path.stem}"):
                metrics, predictions = evaluate_fold_localization(
                    root=args.root,
                    split_path=fold_path,
                    extractor=extractor,
                    memory=memory,
                    device=device,
                )

                mlflow.log_params(config)
                mlflow.log_metrics({**metrics, **info})
                mlflow.set_tags(
                    {
                        "category": category,
                        "held_out": fold_path.stem.removeprefix("fold_"),
                        "split_sha256": file_sha256(fold_path),
                        "git_commit": git["commit"],
                        "git_dirty": git["dirty"],
                    }
                )
                log_predictions(predictions)

            print(
                f"[{i}/{n_runs}] {category} / {fold_path.stem} : "
                f"image unseen {metrics['test_unseen_auroc']:.3f} | "
                f"AUPRO@0,3 {metrics['test_unseen_aupro_30']:.3f} | "
                f"AUPRO@0,05 {metrics['test_unseen_aupro_05']:.3f} | "
                f"signalés@0,05 {metrics['test_unseen_hit_05']:.3f}"
            )

    print(f"\n{n_runs} runs terminés.")


if __name__ == "__main__":
    main()
