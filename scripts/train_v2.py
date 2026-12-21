"""Entraînement et évaluation du pipeline PatchCore (V2) sur MVTec AD."""

import argparse
from pathlib import Path
from typing import Any

import mlflow
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from anomaly_qc.data.dataset import MVTecDataset, load_samples
from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.models.patchcore import (
    PatchFeatureExtractor,
    build_memory_bank,
    greedy_coreset,
    score_images,
)
from anomaly_qc.tracking import file_sha256, git_info, log_predictions

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_eval_loader(
    root: Path,
    split_path: Path,
    set_names: list[str],
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
) -> tuple[list[tuple[str, int]], DataLoader]:
    """Crée le loader d'évaluation d'un ou plusieurs ensembles d'un fold.

    Toujours avec les transformations d'évaluation et sans mélange : les
    scores doivent rester dans l'ordre des samples, pour être associés à
    leurs chemins d'images.

    Args:
        root: Dossier racine de MVTec AD.
        split_path: Fichier du fold.
        set_names: Ensembles à charger, par exemple ``["test_seen"]``.
        device: Appareil de calcul ; pin_memory en découle.
        batch_size: Nombre d'images par batch.
        num_workers: Processus de chargement des images.

    Returns:
        Les couples (chemin, étiquette), dans l'ordre du loader, et le loader.
    """
    transforms = build_transforms(train=False)
    samples = load_samples(split_path, set_names)
    dataset = MVTecDataset(root, samples, transforms)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    return samples, loader


def build_category_memory(
    root: Path,
    split_path: Path,
    extractor: PatchFeatureExtractor,
    device: torch.device,
    *,
    ratio: float,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Construit la banque de mémoire d'une catégorie, puis son coreset.

    La banque est construite sur train_normal, avec les transformations
    d'évaluation : pas d'augmentation aléatoire, pour que les patchs normaux
    soient décrits comme le seront les images de test. train_normal étant le
    même dans tous les folds d'une catégorie, n'importe lequel convient.

    Args:
        root: Dossier racine de MVTec AD.
        split_path: Un fichier de fold de la catégorie.
        extractor: Extracteur déjà placé sur ``device``.
        device: Appareil de calcul.
        ratio: Part de la banque gardée dans le coreset (0.1 pour 10 %).
        batch_size: Nombre d'images par batch.
        num_workers: Processus de chargement des images.

    Returns:
        Le coreset sur ``device``, et les informations à enregistrer :
        ``bank_size``, ``coreset_size`` et ``coverage_radius``.
    """

    _, loader = make_eval_loader(
        root,
        split_path,
        ["train_normal"],
        device,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    bank = build_memory_bank(
        extractor=extractor,
        loader=loader,
        device=device,
    )

    indices, coverage_radius = greedy_coreset(
        bank=bank,
        ratio=ratio,
        device=device,
    )

    memory = bank[indices].to(device)

    info: dict[str, float] = {
        "bank_size": float(bank.shape[0]),
        "coreset_size": float(memory.shape[0]),
        "coverage_radius": coverage_radius,
    }

    return memory, info


def evaluate_fold_patchcore(
    root: Path,
    split_path: Path,
    extractor: PatchFeatureExtractor,
    memory: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Note les images de test d'un fold et calcule leurs AUROC.

    Le coreset est celui de la catégorie, construit une seule fois. Le format
    de sortie est celui d'evaluate_fold (V1), pour que les prédictions des
    deux versions se comparent avec les mêmes outils.

    Args:
        root: Dossier racine de MVTec AD.
        split_path: Fichier du fold à évaluer.
        extractor: Extracteur déjà placé sur ``device``.
        memory: Coreset de la catégorie, déjà placé sur ``device``.
        device: Appareil de calcul.
        batch_size: Nombre d'images par batch.
        num_workers: Processus de chargement des images.

    Returns:
        Les AUROC (``test_seen_auroc``, ``test_unseen_auroc``) et une ligne de
        prédiction par image, avec ``set``, ``path``, ``label`` et ``score``.
    """

    aurocs: dict[str, float] = {}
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

        scores, labels = score_images(
            extractor=extractor,
            memory=memory,
            loader=loader,
            device=device,
        )

        aurocs[f"{set_name}_auroc"] = float(roc_auc_score(labels, scores))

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

    return aurocs, predictions


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=("Évaluation de PatchCore (V2) sur MVTec AD.")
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
        "--experiment",
        default="v2-patchcore",
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=0.1,
        help="Part de la banque de mémoire gardée dans le coreset (défaut : 0.1).",
    )
    return parser.parse_args()


def plan_folds(splits_dir: str | Path, categories: list[str]) -> dict[str, list[Path]]:
    """Liste les folds de chaque catégorie, dans un ordre stable.

    Raises:
        ValueError: Si une catégorie demandée n'a aucun fichier de fold, par
            exemple à cause d'une faute de frappe : sans cette vérification,
            elle serait ignorée en silence.
    """
    folds_by_category: dict[str, list[Path]] = {}

    for category in categories:
        # sorted : un ordre stable, le même à chaque lancement.
        fold_paths = sorted(Path(splits_dir, category).glob("fold_*.json"))
        if not fold_paths:
            raise ValueError(
                f"Aucun fold trouvé pour la catégorie '{category}' dans {splits_dir}."
            )
        folds_by_category[category] = fold_paths

    return folds_by_category


def main() -> None:
    """Évalue PatchCore sur chaque fold et enregistre les runs dans MLflow.

    La banque et le coreset sont construits une seule fois par catégorie,
    puis servent à tous ses folds. Un run MLflow par fold, avec les mêmes
    tags que la V1, pour que bootstrap_v1.py les regroupe de la même façon.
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
                aurocs, predictions = evaluate_fold_patchcore(
                    root=args.root,
                    split_path=fold_path,
                    extractor=extractor,
                    memory=memory,
                    device=device,
                )

                mlflow.log_params(config)
                mlflow.log_metrics({**aurocs, **info})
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
                f"seen {aurocs['test_seen_auroc']:.3f}, "
                f"unseen {aurocs['test_unseen_auroc']:.3f}"
            )

        print(f"\n{n_runs} runs terminés.")


if __name__ == "__main__":
    main()
