"""Tests du module d'entraînement de la V1 (trainer.py)."""

import pytest
import torch

from anomaly_qc.training.trainer import compute_class_weights


def test_compute_class_weights_values() -> None:
    """Vérifie les poids "balanced" et leur ordre sur un cas calculé à la main.

    3 normales et 1 défaut, total 4 : la classe 0 reçoit 4 / (2 × 3) = 2/3,
    la classe 1 reçoit 4 / (2 × 1) = 2. La position i doit être le poids de
    la classe i, car CrossEntropyLoss applique weight[c] aux images de label
    c : des poids inversés renforceraient le déséquilibre au lieu de le
    compenser.
    """
    samples = [
        ("a.png", 0),
        ("b.png", 0),
        ("c.png", 0),
        ("d.png", 1),
    ]

    weights = compute_class_weights(samples, num_classes=2)
    expected = torch.tensor([2 / 3, 2.0], dtype=torch.float32)

    # assert_close tolère les arrondis des floats, contrairement à ==.
    torch.testing.assert_close(weights, expected)


def test_compute_class_weights_missing_class_raises() -> None:
    """Refuse un ensemble sans défaut : le poids de la classe 1 serait infini."""
    samples = [("a.png", 0), ("b.png", 0)]

    with pytest.raises(ValueError, match="n'a aucune image"):
        compute_class_weights(samples, num_classes=2)


def test_compute_class_weights_unexpected_label_raises() -> None:
    """Refuse une étiquette hors de 0..num_classes-1, qui fausserait les poids.

    Les classes 0 et 1 sont présentes : seule l'étiquette 2 pose problème, le
    test ne vérifie donc qu'une erreur à la fois.
    """
    samples = [("a.png", 0), ("b.png", 1), ("c.png", 2)]

    with pytest.raises(ValueError, match="Étiquettes inattendues"):
        compute_class_weights(samples, num_classes=2)
