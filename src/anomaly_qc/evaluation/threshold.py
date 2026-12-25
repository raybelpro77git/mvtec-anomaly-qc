"""Seuil de décision sur le score image, choisi selon le coût des erreurs.

Convention : une pièce est rejetée si son score atteint le seuil
(``score >= seuil``), comme un pixel est allumé dans les métriques de
localisation. Les coûts sont exprimés en unités de fausse alarme : une
fausse alarme coûte 1, un défaut raté coûte ``cost_ratio``.
"""

import numpy as np

from anomaly_qc.evaluation.bootstrap import stratified_resample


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


def cost_optimal_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    prevalence: float = 0.01,
    cost_ratio: float = 50.0,
) -> tuple[float, float]:
    """Choisit le seuil qui minimise le coût moyen des erreurs.

    Le coût ne change qu'en traversant un score : on teste donc un seuil au
    milieu de chaque paire de scores voisins, plus un seuil sous le plus
    petit (tout rejeter) et un au-dessus du plus grand (tout accepter). Un
    milieu laisse la même marge des deux côtés. À coût égal, le seuil le
    plus bas est gardé : on préfère rater moins de défauts.

    Args:
        scores: Scores image de la validation, jamais ceux du test.
        labels: Étiquettes, 1 pour un défaut, 0 pour une normale.
        prevalence: Part de pièces défectueuses en production, dans ]0, 1[.
        cost_ratio: Coût d'un défaut raté divisé par celui d'une fausse alarme.

    Returns:
        Le seuil choisi et son coût moyen par pièce.

    Raises:
        ValueError: Pour les cas de ``expected_cost`` et ``error_rates``.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)

    if scores.size == 0:
        raise ValueError("scores ne doit pas être vide.")

    unique = np.unique(scores)
    mid_points = (unique[:-1] + unique[1:]) / 2
    thresholds = np.concatenate(([unique[0] - 1], mid_points, [unique[-1] + 1]))

    costs = [
        expected_cost(
            scores,
            labels,
            threshold,
            prevalence=prevalence,
            cost_ratio=cost_ratio,
        )
        for threshold in thresholds
    ]

    id_min_cost = np.argmin(costs)

    return float(thresholds[id_min_cost]), float(costs[id_min_cost])


def bootstrap_thresholds(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    prevalence: float,
    cost_ratio: float,
    n_resamples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Mesure la sensibilité du seuil optimal par rééchantillonnage stratifié.

    Le modèle et ses scores restent fixes : seules les pièces de la validation
    changent d'un tirage à l'autre. Une forte dispersion des seuils montre que
    le choix dépend de l'échantillon de validation plutôt que du modèle.

    Args:
        scores: Scores d'anomalie sur le jeu de validation.
        labels: Étiquettes binaires correspondantes (0 : normal, 1 : défaut).
        prevalence: Prévalence attendue des défauts en production.
        cost_ratio: Rapport coût d'un faux négatif / coût d'un faux positif.
        n_resamples: Nombre de tirages bootstrap à effectuer.
        seed: Graine du générateur aléatoire pour la reproductibilité.

    Returns:
        Tableau NumPy de taille ``n_resamples`` contenant les seuils obtenus.

    Raises:
        ValueError: Si ``n_resamples`` est inférieur à 1.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples doit être >= 1, reçu {n_resamples}.")

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)

    rng = np.random.default_rng(seed)
    thresholds = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        indices = stratified_resample(labels, rng)
        # On ignore le coût minimal renvoyé pour ne conserver que le seuil.
        threshold, _ = cost_optimal_threshold(
            scores[indices],
            labels[indices],
            prevalence=prevalence,
            cost_ratio=cost_ratio,
        )
        thresholds[i] = threshold

    return thresholds
