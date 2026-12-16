"""Transformations des images MVTec AD pour les modèles pré-entraînés sur ImageNet.

Les mêmes transformations d'évaluation servent au test, à la V2 et à l'API de
démo : une image doit être préparée exactement comme pendant l'entraînement,
sinon les prédictions ne sont plus fiables.
"""

import torch
from torchvision.transforms import v2

# Moyenne et écart-type des canaux RGB sur ImageNet. Les réseaux pré-entraînés
# de torchvision ont appris sur des images normalisées avec ces valeurs : les
# nôtres doivent l'être de la même façon pour que leurs poids restent pertinents.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool, image_size: int = 224) -> v2.Compose:
    """Renvoie les transformations d'entraînement (avec augmentations) ou d'évaluation.

    Args:
        train: True pour l'entraînement (ajoute les retournements aléatoires),
            False pour la validation et le test (transformations déterministes).
        image_size: Côté de l'image carrée en sortie, en pixels. 224 est la
            taille d'entraînement des ResNet de torchvision.

    Returns:
        Une transformation qui prend une image PIL en RGB et renvoie un tenseur
        float32 normalisé de forme (3, image_size, image_size).
    """
    # Redimensionner en premier : les étapes suivantes travaillent sur une
    # image de 224 px au lieu de 1 024 px, donc plus vite.
    steps: list = [v2.Resize((image_size, image_size))]

    if train:
        # Seulement des retournements : ils ne peuvent ni effacer ni imiter un
        # défaut (une rayure retournée reste une rayure). Pas de recadrage
        # aléatoire, qui pourrait couper un défaut près du bord, ni de
        # variation de couleur, qui fabriquerait de faux défauts "color" sur carpet.
        steps.extend(
            [
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(),
            ]
        )

    # ToImage + ToDtype(scale=True) remplacent l'ancien ToTensor en rendant
    # explicite le passage des pixels de 0-255 (entiers) à 0-1 (flottants).
    steps.extend(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return v2.Compose(steps)
