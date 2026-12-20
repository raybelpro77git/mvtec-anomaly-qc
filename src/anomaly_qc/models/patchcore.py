"""PatchCore : détection d'anomalies par distance aux patchs normaux.

Un ResNet-18 gelé, pré-entraîné sur ImageNet, décrit chaque image par une
grille de vecteurs, un par patch. Aucun poids n'est appris.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.feature_extraction import create_feature_extractor


class PatchFeatureExtractor(nn.Module):
    """Extrait une grille de vecteurs de patchs à partir d'un ResNet-18 gelé.

    Les sorties de layer2 (128 canaux) et de layer3 (256 canaux) sont lissées
    sur un voisinage 3 × 3, à leur propre résolution, puis layer3 est agrandi
    à la grille de layer2 et les deux sont concaténées. Pour une image de
    224 × 224, la sortie a la forme (B, 384, 28, 28).

    Args:
        pretrained: True pour les poids ImageNet (environ 45 Mo, téléchargés
            au premier appel). False pour des poids aléatoires, suffisants
            dans les tests qui ne vérifient que les formes.
    """

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)

        self.feature_extractor = create_feature_extractor(
            model, return_nodes=["layer2", "layer3"]
        )

        for p in self.feature_extractor.parameters():
            p.requires_grad = False

        self.eval()

    def train(self, mode: bool = True) -> "PatchFeatureExtractor":
        """Reste toujours en mode eval : l'extracteur n'est jamais entraîné."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Renvoie les vecteurs de patchs de forme (B, 384, H/8, W/8).

        Args:
            x: Images normalisées comme pour ImageNet, de forme (B, 3, H, W).
        """
        out = self.feature_extractor(x)

        f2 = out["layer2"]
        f3 = out["layer3"]

        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)

        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)

        return torch.cat([f2, f3], dim=1)
