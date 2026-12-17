"""Entraînement du classifieur de la V1 : loss pondérée, époques, évaluation."""

from collections import Counter

import torch


def compute_class_weights(
    samples: list[tuple[str, int]], num_classes: int = 2
) -> torch.Tensor:
    """Calcule les poids de classes "balanced" à partir des étiquettes.

    Chaque classe reçoit le poids total / (num_classes × effectif de la classe),
    la même formule que class_weight="balanced" de scikit-learn. Passés à
    nn.CrossEntropyLoss(weight=...), ces poids compensent le déséquilibre :
    sans eux, le modèle aurait intérêt à répondre presque toujours "normal".

    Args:
        samples: Les couples (chemin, étiquette) de l'ensemble d'entraînement.
        num_classes: Nombre de classes ; 2 pour la V1 (normal, défaut).

    Returns:
        Un tenseur float32 de taille num_classes. Par exemple, pour carpet avec
        cut retiré (224 normales, 44 défauts) : tensor([0.5982, 3.0455]).

    Raises:
        ValueError: Si une étiquette sort de 0..num_classes-1, ou si une classe
            n'a aucune image (son poids serait infini).
    """
    counts = Counter(label for _, label in samples)
    total = len(samples)

    # Une étiquette hors limites serait ignorée par la boucle ci-dessous, mais
    # comptée dans total : elle fausserait tous les poids sans rien signaler.
    unexpected = set(counts) - set(range(num_classes))
    if unexpected:
        raise ValueError(f"Étiquettes inattendues : {sorted(unexpected)}")

    weights = []
    for cls in range(num_classes):
        count = counts.get(cls, 0)
        if count == 0:
            raise ValueError(
                f"La classe {cls} n'a aucune image dans samples ; impossible de calculer son poids."
            )
        weights.append(total / (num_classes * count))

    # float32 : le type attendu par CrossEntropyLoss, qui refuserait du float64.
    return torch.tensor(weights, dtype=torch.float32)
