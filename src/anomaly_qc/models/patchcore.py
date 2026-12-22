"""PatchCore : détection d'anomalies par distance aux patchs normaux.

Un ResNet-18 gelé, pré-entraîné sur ImageNet, décrit chaque image par une
grille de vecteurs, un par patch. Aucun poids n'est appris.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms.v2.functional import gaussian_blur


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


def build_memory_bank(
    extractor: PatchFeatureExtractor,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    """Rassemble les vecteurs de tous les patchs des images normales.

    Chaque batch est passé dans l'extracteur, puis sa grille de patchs est
    aplatie en une ligne par patch. Les morceaux sont ramenés sur le CPU au
    fur et à mesure, pour laisser la mémoire du GPU libre.

    Args:
        extractor: Extracteur déjà placé sur ``device``.
        loader: Images normales uniquement (train_normal), sans mélange.
        device: Appareil sur lequel envoyer les images.

    Returns:
        Tenseur de forme ``(n_images × H/8 × W/8, 384)`` sur le CPU, une
        ligne par patch.

    Raises:
        ValueError: Si le loader ne contient aucune image.
    """

    patches_list: list[torch.Tensor] = []

    for images, _ in loader:
        images = images.to(device)

        features = extractor(images)

        patches = features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])

        patches_list.append(patches.cpu())

    if not patches_list:
        raise ValueError("Le loader est vide : aucune image à extraire.")

    return torch.cat(patches_list, dim=0)


def greedy_coreset(
    bank: torch.Tensor,
    ratio: float,
    *,
    device: torch.device,
    seed: int = 0,
) -> tuple[torch.Tensor, float]:
    """Choisit un sous-ensemble de la banque qui la couvre au mieux (k-center).

    À chaque étape, on ajoute le vecteur le plus éloigné de ceux déjà
    choisis. Les motifs normaux rares sont ainsi gardés, alors qu'un tirage
    aléatoire garderait surtout les motifs fréquents. On ne calcule à chaque
    tour que les distances au nouveau point, et ``torch.minimum`` met à jour
    la distance de chaque vecteur à son représentant.

    Args:
        bank: Banque de mémoire de forme ``(n, d)``.
        ratio: Part de la banque à garder, dans ]0, 1] (0.1 pour 10 %).
        device: Appareil de calcul ; le GPU rend la sélection bien plus rapide.
        seed: Seed du choix du premier vecteur, pour un résultat reproductible.

    Returns:
        Les positions des ``max(1, int(n × ratio))`` vecteurs choisis, sur le
        CPU, et le rayon de couverture : la plus grande distance entre un
        vecteur de la banque et le vecteur choisi le plus proche.

    Raises:
        ValueError: Si ``ratio`` n'est pas dans ]0, 1] ou si la banque est vide.
    """
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"ratio doit être dans l'intervalle ]0, 1], reçu : {ratio}")
    if len(bank) == 0:
        raise ValueError("La banque mémoire est vide.")

    bank = bank.to(device)
    k = max(1, int(len(bank) * ratio))

    generator = torch.Generator().manual_seed(seed)
    first = int(torch.randint(len(bank), (1,), generator=generator))

    selected: list[int] = [first]
    min_dist = torch.cdist(bank, bank[first : first + 1]).squeeze(1)

    for _ in range(k - 1):
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        new_dist = torch.cdist(bank, bank[idx : idx + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, new_dist)

    coverage_radius = min_dist.max().item()

    return torch.tensor(selected, dtype=torch.long), coverage_radius


def anomaly_maps(
    features: torch.Tensor,
    memory: torch.Tensor,
    *,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Calcule la distance de chaque patch à son plus proche voisin normal.

    La grille des distances forme la carte d'anomalie : une zone éloignée de
    tous les patchs normaux du coreset y apparaît en valeurs élevées. Le score
    d'une image est le maximum de sa carte. Les distances sont calculées par
    morceaux de ``chunk_size`` patchs, pour limiter la mémoire utilisée par
    la matrice des distances.

    Args:
        features: Sortie de l'extracteur, de forme ``(B, C, H, W)``.
        memory: Coreset de forme ``(M, C)``, sur le même device que
            ``features``.
        chunk_size: Nombre de patchs traités à la fois.

    Returns:
        Carte d'anomalie de forme ``(B, H, W)``.

    Raises:
        ValueError: Si ``features`` et ``memory`` n'ont pas le même nombre de
            canaux.
    """
    b, c, h, w = features.shape
    if c != memory.shape[1]:
        raise ValueError(
            f"Nombre de canaux incompatible : features en a {c}, "
            f"memory en a {memory.shape[1]}."
        )

    patches = features.permute(0, 2, 3, 1).reshape(-1, c)

    min_distances: list[torch.Tensor] = []

    chunks = torch.split(patches, chunk_size)
    for chunk in chunks:
        dist = torch.cdist(chunk, memory)
        min_distances.append(dist.min(dim=1).values)

    return torch.cat(min_distances, dim=0).reshape(b, h, w)


def score_images(
    extractor: PatchFeatureExtractor,
    memory: torch.Tensor,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[float], list[int]]:
    """Note chaque image du loader par la distance de son patch le plus anormal.

    Le score d'une image est le maximum de sa carte d'anomalie : une image est
    jugée aussi anormale que son patch le plus éloigné des patchs normaux.

    Args:
        extractor: Extracteur déjà placé sur ``device``.
        memory: Coreset de forme ``(M, 384)``, déjà placé sur ``device``.
        loader: Images à noter, sans mélange, pour garder l'ordre des chemins.
        device: Appareil sur lequel envoyer les images.

    Returns:
        Les scores et les étiquettes des images, dans l'ordre du loader.
    """

    scores: list[float] = []
    labels: list[int] = []

    for images, batch_labels in loader:
        images = images.to(device)

        features = extractor(images)

        maps = anomaly_maps(features, memory)

        batch_scores = maps.amax(dim=(1, 2))

        scores.extend(batch_scores.cpu().tolist())
        labels.extend(batch_labels.tolist())

    return scores, labels


def upsample_maps(
    maps: torch.Tensor, *, size: int = 224, sigma: float = 4.0
) -> torch.Tensor:
    """Agrandit les cartes d'anomalie à la taille de l'image, puis les lisse.

    L'agrandissement est bilinéaire : les cartes contiennent des distances
    continues, et une interpolation entre deux cases voisines ne crée pas de
    valeur fausse. Le flou gaussien efface ensuite les marches de la grille
    des patchs. sigma = 4 est la valeur de l'article de PatchCore, fixée
    d'avance plutôt que réglée sur le test.

    Args:
        maps: Cartes d'anomalie de forme ``(B, H, W)``, par exemple 28 × 28.
        size: Côté des cartes carrées en sortie, en pixels.
        sigma: Écart-type du flou gaussien, en pixels de la carte agrandie.
            0 désactive le lissage.

    Returns:
        Cartes de forme ``(B, size, size)``.
    """
    maps = maps.unsqueeze(1)

    maps = F.interpolate(maps, size=(size, size), mode="bilinear", align_corners=False)

    if sigma > 0:
        kernel_size = 2 * int(4 * sigma + 0.5) + 1
        maps = gaussian_blur(
            maps, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma]
        )

    maps = maps.squeeze(1)

    return maps


@torch.no_grad()
def localize_images(
    extractor: PatchFeatureExtractor,
    memory: torch.Tensor,
    loader: DataLoader,
    device: torch.device,
    *,
    size: int = 224,
    sigma: float = 4.0,
) -> tuple[torch.Tensor, list[float], list[int]]:
    """Note chaque image et renvoie sa carte de chaleur à la taille de l'image.

    Le score d'une image est le maximum de sa carte brute (28 × 28), avant
    agrandissement : il est donc identique à celui de ``score_images``, et
    l'AUROC image de la V3 retombe sur celui de la V2. Les cartes agrandies
    sont ramenées sur le CPU à chaque batch, pour ne pas les accumuler sur
    le GPU.

    Args:
        extractor: Extracteur déjà placé sur ``device``.
        memory: Coreset de forme ``(M, 384)``, déjà placé sur ``device``.
        loader: Images à localiser, sans mélange, pour garder l'ordre des chemins.
        device: Appareil sur lequel envoyer les images.
        size: Côté des cartes de chaleur en sortie, en pixels.
        sigma: Écart-type du flou gaussien ; 0 le désactive.

    Returns:
        Les cartes de chaleur de forme ``(N, size, size)`` sur le CPU, puis
        les scores et les étiquettes des images, dans l'ordre du loader.

    Raises:
        ValueError: Si le loader ne contient aucune image.
    """
    list_heatmaps: list[torch.Tensor] = []
    list_scores: list[float] = []
    list_labels: list[int] = []

    for images, batch_labels in loader:
        list_labels.extend(batch_labels.tolist())

        images = images.to(device)

        features = extractor(images)

        maps = anomaly_maps(features, memory)

        batch_scores = maps.amax(dim=(1, 2))
        list_scores.extend(batch_scores.cpu().tolist())

        heatmaps = upsample_maps(maps, size=size, sigma=sigma).cpu()
        list_heatmaps.append(heatmaps)

    if not list_heatmaps:
        raise ValueError("Le loader est vide : aucune image à localiser.")

    return torch.cat(list_heatmaps, dim=0), list_scores, list_labels
