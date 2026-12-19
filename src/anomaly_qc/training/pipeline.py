"""Pipeline de la V1 : DataLoaders, entraînement d'un fold et évaluation."""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from anomaly_qc.data.dataset import MVTecDataset, load_samples
from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.models.classifier import build_classifier
from anomaly_qc.training.seed import set_seed
from anomaly_qc.training.trainer import compute_class_weights, evaluate, fit


def build_loaders(
    root: str | Path,
    *,
    train_samples: list[tuple[str, int]],
    val_samples: list[tuple[str, int]],
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:
    """Crée les DataLoaders d'entraînement et de validation d'un fold.

    Tous les arguments sauf root sont nommés : train_samples et val_samples
    ont le même type, et les inverser passerait sans erreur en faussant
    toute la validation.

    Args:
        root: Racine du dataset, à laquelle les chemins sont relatifs.
        train_samples: Les couples (chemin, étiquette) d'entraînement.
        val_samples: Les couples (chemin, étiquette) de validation.
        batch_size: Le nombre d'images par batch.
        num_workers: Le nombre de processus qui chargent les images en
            parallèle.
        pin_memory: True sur GPU, pour accélérer les transferts ; False sur
            CPU, où il est inutile et provoque un avertissement.

    Returns:
        Le couple (train_loader, val_loader). L'entraînement a les
        augmentations et le mélange ; la validation n'a ni l'un ni l'autre,
        pour que les scores restent dans l'ordre des samples.
    """
    train_ds = MVTecDataset(root, train_samples, build_transforms(train=True))
    val_ds = MVTecDataset(root, val_samples, build_transforms(train=False))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # Un dernier batch d'une seule image ferait planter les BatchNorm en
        # mode train (variance d'un seul élément). Le mélange change à chaque
        # époque : les images écartées ne sont pas toujours les mêmes.
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


def train_fold(
    root: str | Path,
    split_path: str | Path,
    *,
    seed: int,
    device: torch.device,
    epochs: int = 20,
    patience: int = 5,
    lr: float = 1e-4,
    batch_size: int = 32,
    num_workers: int = 4,
    freeze_backbone: bool = False,
) -> dict[str, Any]:
    """Entraîne le classifieur de la V1 sur un fold, avec une seed donnée.

    Enchaîne : seed, samples du fold, poids de classes, DataLoaders, modèle,
    optimiseur, puis fit. La seed est fixée en tout premier : elle détermine
    une suite de tirages, et toute opération aléatoire placée avant la
    décalerait.

    Les valeurs par défaut sont la configuration principale de la V1 : un
    fine-tuning complet, la baseline supervisée la plus forte, pour une
    comparaison loyale avec la V2. Le backbone gelé (freeze_backbone=True,
    lr=1e-3) est une ablation lancée sur les mêmes folds et seeds.

    Args:
        root: Racine du dataset, à laquelle les chemins du split sont relatifs.
        split_path: Le fichier JSON du fold.
        seed: La seed du run ; à choisir explicitement, pas de valeur par défaut.
        device: Le périphérique de calcul ; pin_memory en découle.
        epochs: Le nombre maximal d'époques.
        patience: Le nombre d'époques sans amélioration avant l'arrêt.
        lr: Le taux d'apprentissage d'Adam. 1e-4 pour un fine-tuning complet :
            assez faible pour ajuster le backbone sans effacer ce qu'il a
            appris sur ImageNet. Avec freeze_backbone=True, seule la tête part
            de zéro et 1e-3 convient mieux.
        batch_size: Le nombre d'images par batch.
        num_workers: Le nombre de processus de chargement des images.
        freeze_backbone: Si True, seule la tête fc apprend, et le modèle reste
            en mode eval pendant l'entraînement. False par défaut : tout le
            réseau apprend.

    Returns:
        Un dictionnaire avec "model" (le classifieur avec les poids de la
        meilleure époque) et toutes les clés renvoyées par fit : history,
        best_epoch, best_val_auroc, best_val_loss, epochs_run, stopped_early.
    """
    set_seed(seed)

    train_samples = load_samples(split_path, ["train_normal", "train_defect"])
    val_samples = load_samples(split_path, ["val_normal", "val_defect"])

    train_loader, val_loader = build_loaders(
        root,
        train_samples=train_samples,
        val_samples=val_samples,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_classifier(freeze_backbone=freeze_backbone).to(device)
    weights = compute_class_weights(train_samples).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    # Seuls les paramètres entraînables : avec un backbone gelé, Adam ne garde
    # pas d'états inutiles pour les 11 millions de poids qui ne bougent pas.
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        patience=patience,
        # Indispensable : sans lui, fit mettrait le modèle en train() et les
        # BatchNorm du backbone "gelé" changeraient quand même.
        freeze_backbone=freeze_backbone,
    )

    return {"model": model, **result}


def evaluate_fold(
    model: nn.Module,
    root: str | Path,
    split_path: str | Path,
    *,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Évalue le modèle entraîné sur les deux ensembles de test du fold.

    test_seen contient des défauts des types vus à l'entraînement ;
    test_unseen, le type retiré du fold. L'AUROC sur test_unseen est la
    métrique principale de la V1 : elle mesure la détection d'un défaut
    jamais vu, la limite qu'une approche supervisée est censée révéler.

    Les prédictions image par image sont renvoyées aussi : les intervalles
    de confiance par bootstrap et le choix du seuil (V3) en ont besoin, et
    le chemin de chaque image permet de retrouver celles qui sont mal
    classées.

    Args:
        model: Le classifieur entraîné, déjà sur device.
        root: Racine du dataset, à laquelle les chemins du split sont relatifs.
        split_path: Le fichier JSON du fold.
        device: Le périphérique de calcul ; pin_memory en découle.
        batch_size: Le nombre d'images par batch.
        num_workers: Le nombre de processus de chargement des images.

    Returns:
        Le couple (aurocs, predictions) :
            - aurocs : {"test_seen_auroc": ..., "test_unseen_auroc": ...} ;
            - predictions : une ligne par image de test, de la forme
              {"set", "path", "label", "score"}, où score est la probabilité
              de défaut. Les images de test/good figurent dans les deux
              ensembles, donc deux fois.
    """
    # Sans poids de classes : sur le test, seule l'AUROC compte, et la loss
    # n'est calculée que parce qu'evaluate en a besoin.
    criterion = nn.CrossEntropyLoss()
    # Créés une seule fois, communs aux deux ensembles.
    transforms = build_transforms(train=False)
    pin_memory = device.type == "cuda"

    aurocs: dict[str, float] = {}
    predictions: list[dict[str, Any]] = []

    for set_name in ("test_seen", "test_unseen"):
        samples = load_samples(split_path, [set_name])
        dataset = MVTecDataset(root, samples, transforms)
        # Sans mélange : les scores doivent rester dans l'ordre des samples.
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        metrics = evaluate(
            model=model, loader=loader, criterion=criterion, device=device
        )
        aurocs[f"{set_name}_auroc"] = metrics["auroc"]

        # strict=True : une différence de longueur entre les samples et les
        # scores lèverait une erreur au lieu de décaler les lignes en silence.
        # int() et float() : types Python ordinaires, prêts pour le CSV.
        for (path, _), label, score in zip(
            samples, metrics["labels"], metrics["scores"], strict=True
        ):
            predictions.append(
                {
                    "set": set_name,
                    "path": path,
                    "label": int(label),
                    "score": float(score),
                }
            )

    return aurocs, predictions
