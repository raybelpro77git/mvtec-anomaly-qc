"""Tests du module d'entraînement de la V1 (trainer.py)."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from anomaly_qc.training import trainer
from anomaly_qc.training.trainer import compute_class_weights, evaluate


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


class ScoreEqualsInputModel(nn.Module):
    """Faux modèle dont on contrôle les scores : logits = (-x, x).

    Après softmax, la probabilité de défaut (classe 1) augmente avec x. On
    choisit donc l'ordre des scores en choisissant les valeurs de x, sans
    entraînement ni vraies images.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x, x), dim=1)


def _make_loader(x: torch.Tensor, y: torch.Tensor) -> DataLoader:
    """Crée un DataLoader de validation à partir de tenseurs.

    batch_size=2 sur 5 exemples donne 3 batchs dont un incomplet : la
    concaténation des scores et des étiquettes est vraiment testée.
    shuffle=False, comme pour toute évaluation : l'ordre des sorties doit
    suivre celui des données.
    """
    return DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)


def test_evaluate_perfect_ranking() -> None:
    """Tous les défauts ont un score plus haut que les normales : AUROC = 1.

    Vérifie aussi que scores et étiquettes couvrent tous les exemples, dans
    l'ordre d'origine, et que les scores sont des probabilités.
    """
    x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([0, 0, 1, 1, 1])

    metrics = evaluate(
        model=ScoreEqualsInputModel(),
        loader=_make_loader(x, y),
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
    )

    assert metrics["auroc"] == 1.0
    assert len(metrics["scores"]) == len(x)
    assert metrics["labels"].tolist() == [0, 0, 1, 1, 1]
    # Probabilités issues du softmax : forcément entre 0 et 1.
    assert ((metrics["scores"] >= 0) & (metrics["scores"] <= 1)).all()


def test_evaluate_inverted_ranking() -> None:
    """Les défauts ont les scores les plus bas : AUROC = 0.

    Garantit que le score est la probabilité de la classe 1 ([:, 1] du
    softmax) : avec [:, 0], ce test et le précédent s'inverseraient.
    """
    x = torch.tensor([[3.0], [2.0], [-1.0], [-2.0], [-3.0]])
    y = torch.tensor([0, 0, 1, 1, 1])

    metrics = evaluate(
        model=ScoreEqualsInputModel(),
        loader=_make_loader(x, y),
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
    )

    assert metrics["auroc"] == 0.0


def test_fit_stops_early_and_restores_best_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vérifie la meilleure époque, l'arrêt anticipé et le rechargement.

    train_one_epoch et evaluate sont remplacées par de fausses fonctions :
    l'AUROC de chaque époque est écrite à l'avance, et chaque époque écrit
    son numéro dans l'unique poids du modèle. Avec les AUROC ci-dessous,
    patience=3 et epochs=10 : la meilleure époque est la 3, l'arrêt a lieu
    à l'époque 6. Le poids final doit valoir 3 et non 6 : fit a recopié
    puis rechargé les poids de la meilleure époque.
    """
    val_aurocs = [0.80, 0.90, 0.95, 0.90, 0.90, 0.90]
    model = nn.Linear(1, 1, bias=False)
    # Compteur partagé : evaluate ne reçoit pas le numéro de l'époque.
    calls = {"epoch": 0}

    def fake_train_one_epoch(model: nn.Module, **kwargs) -> float:
        """Simule un entraînement : écrit le numéro de l'époque dans le poids."""
        calls["epoch"] += 1
        # no_grad : PyTorch interdit de modifier sur place un paramètre
        # qui suit les gradients.
        with torch.no_grad():
            model.weight.fill_(calls["epoch"])
        return 0.0

    def fake_evaluate(**kwargs) -> dict:
        """Renvoie l'AUROC prévue pour l'époque en cours ; ignore ses arguments."""
        return {"loss": 0.1, "auroc": val_aurocs[calls["epoch"] - 1]}

    # Remplacement dans le module trainer, là où fit cherche ces noms.
    monkeypatch.setattr(trainer, "train_one_epoch", fake_train_one_epoch)
    monkeypatch.setattr(trainer, "evaluate", fake_evaluate)

    # None suffit : seules les fausses fonctions reçoivent ces arguments.
    result = trainer.fit(
        model=model,
        train_loader=None,
        val_loader=None,
        criterion=None,
        optimizer=None,
        device=torch.device("cpu"),
        epochs=10,
        patience=3,
    )

    assert result["best_epoch"] == 3
    assert result["epochs_run"] == 6
    assert result["stopped_early"] is True
    # 6 si le rechargement manquait ; une autre valeur si la copie était fausse.
    assert model.weight.item() == 3.0
