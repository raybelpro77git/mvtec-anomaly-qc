"""Tests du classifieur de la V1 : forme des sorties, gel du backbone et appel.

Tous les modèles sont construits avec pretrained=False : pas de téléchargement
des poids ImageNet, donc des tests rapides et qui tournent sans réseau dans la CI.
"""

import pytest
import torch

from anomaly_qc.models.classifier import build_classifier


@pytest.mark.parametrize("freeze_backbone", [False, True])
def test_build_classifier_output_and_freeze(freeze_backbone: bool) -> None:
    """Le modèle renvoie 2 logits par image, et seuls les bons paramètres apprennent.

    Args:
        freeze_backbone: True pour tester le backbone gelé, False pour
            l'affinage complet.
    """
    model = build_classifier(pretrained=False, freeze_backbone=freeze_backbone)
    batch = torch.randn(2, 3, 224, 224)

    # Mode évaluation et sans gradients : le test ne fait qu'un passage avant.
    # eval() met les BatchNorm en mode inférence, ce qui évite aussi l'erreur
    # qu'elles lèvent en mode entraînement avec un batch d'une seule image.
    model.eval()
    with torch.no_grad():
        output = model(batch)

    # 2 images, 2 logits chacune (normal, défaut)
    assert output.shape == (2, 2)

    # On compare des noms de paramètres plutôt qu'un nombre : en cas d'échec,
    # la sortie de pytest montre exactement quelles couches sont en trop.
    trainable = {
        name for name, param in model.named_parameters() if param.requires_grad
    }
    if freeze_backbone:
        assert trainable == {"fc.weight", "fc.bias"}
    else:
        all_names = {name for name, _ in model.named_parameters()}
        assert trainable == all_names


def test_build_classifier_requires_keyword_arguments() -> None:
    """Les arguments doivent être nommés : build_classifier(False, True) est refusé.

    Deux booléens passés par position sont faciles à intervertir sans que rien
    ne le signale ; ce test échoue si le * de la signature est supprimé.
    """
    with pytest.raises(TypeError):
        build_classifier(False, True)  # type: ignore[misc]
