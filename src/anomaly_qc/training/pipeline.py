"""Pipeline d'entraînement de la V1 : DataLoaders et entraînement d'un fold."""

from pathlib import Path

from torch.utils.data import DataLoader

from anomaly_qc.data.dataset import MVTecDataset
from anomaly_qc.data.transforms import build_transforms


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
