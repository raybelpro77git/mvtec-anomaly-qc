"""Tests du pipeline d'entraînement (pipeline.py)."""

from pathlib import Path

from anomaly_qc.training.pipeline import build_loaders


def test_build_loaders_drop_last_and_val_completeness(fake_mvtec: Path) -> None:
    """Vérifie drop_last à l'entraînement et l'absence de perte en validation.

    5 images par batchs de 2 : l'entraînement donne 2 batchs pleins (la 5e
    image est écartée par drop_last, qui évite un batch d'une image fatal aux
    BatchNorm) ; la validation donne 3 batchs (2 + 2 + 1), car chaque image
    doit être évaluée. Un batch est aussi chargé pour vérifier toute la
    chaîne : chemins, lecture, transforms.
    """
    samples = [
        ("toy/train/good/000.png", 0),
        ("toy/train/good/001.png", 0),
        ("toy/train/good/002.png", 0),
        ("toy/test/cut/000.png", 1),
        ("toy/test/cut/001.png", 1),
    ]

    # num_workers=0 : chargement dans le processus principal, plus rapide à
    # démarrer pour 5 images, et une erreur éventuelle reste lisible.
    train_loader, val_loader = build_loaders(
        fake_mvtec,
        train_samples=samples,
        val_samples=samples,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )

    assert len(train_loader) == 2
    assert len(val_loader) == 3
    assert len(val_loader.dataset) == 5

    # len() ne charge aucune image : un vrai batch vérifie toute la chaîne.
    images, labels = next(iter(val_loader))
    assert images.shape == (2, 3, 224, 224)
    assert labels.tolist() == [0, 0]
