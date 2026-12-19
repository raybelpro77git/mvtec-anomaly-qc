"""Chargement des images MVTec AD à partir des fichiers de folds.

load_samples lit un fichier de splits/ et renvoie les couples (chemin,
étiquette) des ensembles demandés ; MVTecDataset charge ces images à la
demande pour PyTorch.
"""

import json
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def load_samples(split_path: Path, set_names: list[str]) -> list[tuple[str, int]]:
    """Lit un fold et renvoie les couples (chemin, étiquette) des ensembles demandés.

    Args:
        split_path: Chemin d'un fichier de splits/, par exemple
            splits/carpet/fold_cut.json.
        set_names: Ensembles à réunir, par exemple ["train_normal", "train_defect"]
            pour l'entraînement de la V1.

    Returns:
        Les couples (chemin relatif à data/mvtec_ad, étiquette), avec
        l'étiquette 0 pour une image normale et 1 pour une image défectueuse.

    Raises:
        ValueError: Si un nom ne désigne pas un ensemble d'images du fichier.
    """
    with open(split_path, encoding="utf-8") as f:
        data = json.load(f)

    samples: list[tuple[str, int]] = []
    for set_name in set_names:
        # Les métadonnées (category, held_out, seed) ne sont pas des listes :
        # elles sont refusées comme un nom inconnu, et exclues de la liste
        # des ensembles proposés dans le message.
        if set_name not in data or not isinstance(data[set_name], list):
            available = ", ".join(
                sorted(k for k, v in data.items() if isinstance(v, list))
            )
            raise ValueError(
                f"Ensemble inconnu '{set_name}'. Ensembles disponibles : {available}"
            )

        for rel_path in data[set_name]:
            # L'étiquette se déduit du chemin : dans MVTec AD, seules les images
            # normales sont rangées dans un dossier good/ (train/good ou test/good).
            label = 0 if "/good/" in rel_path else 1
            samples.append((rel_path, label))

    return samples


class MVTecDataset(Dataset):
    """Charge les images d'une liste de couples (chemin, étiquette).

    Les transformations sont passées en paramètre, pour réutiliser la même
    classe à l'entraînement (avec augmentations) et au test (sans).

    Args:
        root: Racine du dataset, à laquelle les chemins sont relatifs. Un str
        est accepté et converti en Path.
        samples: Les couples (chemin, étiquette), par exemple issus de load_samples.
        transform: Transformation appliquée à chaque image, ou None.
    """

    def __init__(
        self,
        root: str | Path,
        samples: list[tuple[str, int]],
        transform: Callable | None = None,
    ):
        # Seuls les chemins sont gardés en mémoire : une image décodée pèse
        # environ 3 Mo, et charger tout le dataset d'avance saturerait la RAM.
        # Conversion immédiate : avec un str, l'opérateur / de __getitem__
        # échouerait seulement à la première image, dans un worker du
        # DataLoader, avec une traceback difficile à relier à la cause.
        self.root = Path(root)
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        """Renvoie le nombre d'images."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        """Charge l'image numéro idx et renvoie (image, étiquette).

        Args:
            idx: Indice de l'image dans samples.

        Returns:
            Le couple (image, étiquette) : l'image est transformée si un
            transform a été fourni, sinon c'est une image PIL en RGB.
        """
        rel_path, label = self.samples[idx]

        # convert("RGB") à l'intérieur du with : il force le décodage des pixels
        # tant que le fichier est ouvert. Il donne aussi 3 canaux aux catégories
        # en niveaux de gris comme screw, ce qu'attend le ResNet pré-entraîné.
        with Image.open(self.root / rel_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
