"""Seuil de décision sur le score image, choisi selon le coût des erreurs.

Convention : une pièce est rejetée si son score atteint le seuil
(``score >= seuil``), comme un pixel est allumé dans les métriques de
localisation. Les coûts sont exprimés en unités de fausse alarme : une
fausse alarme coûte 1, un défaut raté coûte ``cost_ratio``.
"""

import numpy as np


def error_rates(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> tuple[float, float]:
    """Calcule les deux taux d'erreur d'un seuil sur le score image.

    Args:
        scores: Score image de chaque pièce.
        labels: Étiquette de chaque pièce, 1 pour un défaut, 0 pour une normale.
        threshold: Seuil de décision ; une pièce est rejetée si son score
            l'atteint.

    Returns:
        ``(fnr, fpr)`` : la part des défauts acceptés à tort (sous le seuil),
        et la part des normales rejetées à tort (au moins au seuil).

    Raises:
        ValueError: Si les longueurs diffèrent, ou s'il manque des défauts ou
            des normales.
    """
    scores_arr = np.asarray(scores)
    labels_arr = np.asarray(labels)

    if scores_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError(
            "scores et labels doivent avoir la même longueur : "
            f"{scores_arr.shape[0]} vs {labels_arr.shape[0]}."
        )
    if not np.isin(labels_arr, (0, 1)).all():
        raise ValueError("labels ne doit contenir que des 0 et des 1.")

    is_defect = labels_arr == 1
    is_normal = labels_arr == 0

    if not is_defect.any() or not is_normal.any():
        raise ValueError(
            "Il faut au moins une pièce défectueuse et une pièce normale "
            "pour calculer fnr et fpr."
        )

    fnr = float((scores_arr[is_defect] < threshold).mean())
    fpr = float((scores_arr[is_normal] >= threshold).mean())

    return fnr, fpr


def expected_cost(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    *,
    prevalence: float,
    cost_ratio: float,
) -> float:
    """Calcule le coût moyen par pièce d'un seuil, en unités de fausse alarme.

    Le coût pondère chaque taux d'erreur par la fréquence de sa classe en
    production : ``cost_ratio × prevalence × fnr + (1 − prevalence) × fpr``.
    La prévalence et le rapport de coût sont des hypothèses métier, pas des
    mesures du dataset.

    Args:
        scores: Score image de chaque pièce.
        labels: Étiquette de chaque pièce, 1 pour un défaut, 0 pour une normale.
        threshold: Seuil de décision.
        prevalence: Part de pièces défectueuses en production, dans ]0, 1[.
        cost_ratio: Coût d'un défaut raté divisé par celui d'une fausse alarme.

    Returns:
        Le coût moyen par pièce ; 0,15 vaut 15 fausses alarmes pour 100 pièces.

    Raises:
        ValueError: Si ``prevalence`` n'est pas dans ]0, 1[, si ``cost_ratio``
            n'est pas positif, ou pour les cas de ``error_rates``.
    """
    if not (0.0 < prevalence < 1.0):
        raise ValueError(
            "prevalence doit être strictement comprise entre 0 et 1, "
            f"reçu : {prevalence}."
        )
    if cost_ratio <= 0.0:
        raise ValueError(
            f"cost_ratio doit être strictement positif, reçu : {cost_ratio}."
        )

    fnr, fpr = error_rates(scores, labels, threshold)
    return cost_ratio * prevalence * fnr + (1 - prevalence) * fpr
