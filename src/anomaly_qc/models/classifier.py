"""Classifieur supervisé de la V1 : un ResNet-18 pré-entraîné adapté à MVTec AD.

Transfer learning : on réutilise les détecteurs de textures et de formes appris
sur ImageNet, et on remplace seulement la dernière couche pour prédire
normal (0) ou défaut (1).
"""

from torch import nn
from torchvision.models import ResNet, ResNet18_Weights, resnet18


def build_classifier(
    *,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    num_classes: int = 2,
) -> ResNet:
    """Construit un ResNet-18 dont la dernière couche prédit num_classes classes.

    ResNet-18 plutôt qu'un réseau plus gros : avec quelques centaines d'images
    d'entraînement, un grand modèle surapprendrait, et un petit modèle reste
    rapide sur CPU pour la V4 (caméra embarquée).

    Args:
        pretrained: True pour partir des poids ImageNet (environ 45 Mo,
            téléchargés au premier appel). False pour des poids aléatoires,
            suffisants dans les tests qui ne vérifient que les formes.
        freeze_backbone: True pour geler tout le réseau sauf la nouvelle
            dernière couche (1 026 paramètres entraînables au lieu de
            11,2 millions). Attention : les statistiques des BatchNorm
            continuent d'évoluer en mode train(), à gérer dans la boucle
            d'entraînement.
        num_classes: Nombre de sorties de la dernière couche ; 2 pour la V1
            (normal ou défaut).

    Returns:
        Le ResNet-18 modifié, qui renvoie des logits de forme
        (batch, num_classes).
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # La nouvelle couche est créée après le gel : ses paramètres sont neufs,
    # avec requires_grad=True, donc elle reste entraînable même quand le
    # reste du réseau est figé.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model
