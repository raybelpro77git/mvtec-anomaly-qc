"""Briques du pipeline PatchCore, partagées par les scripts de la V2 et de la V3."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from anomaly_qc.data.dataset import MVTecDataset, load_samples
from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.models.patchcore import (
    PatchFeatureExtractor,
    build_memory_bank,
    greedy_coreset,
)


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


def plan_folds(splits_dir: str | Path, categories: list[str]) -> dict[str, list[Path]]:
    """Liste les folds de chaque catégorie, dans un ordre stable.

    Args:
        splits_dir: Dossier contenant un sous-dossier de folds par catégorie.
        categories: Catégories à traiter.

    Returns:
        Pour chaque catégorie, ses fichiers de fold triés par nom.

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
