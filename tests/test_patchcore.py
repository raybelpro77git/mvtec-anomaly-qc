"""Tests unitaires de l'extracteur de caractéristiques PatchCore."""

import pytest
import torch

from anomaly_qc.models.patchcore import PatchFeatureExtractor


@pytest.fixture(scope="module")
def extractor() -> PatchFeatureExtractor:
    """Un extracteur partagé par tous les tests du fichier."""
    return PatchFeatureExtractor(pretrained=False)


def test_extractor_output_shape(extractor: PatchFeatureExtractor) -> None:
    """Vérifie la forme de sortie (2, 384, 28, 28) pour deux images 224×224."""
    x = torch.randn(2, 3, 224, 224)

    out = extractor(x)

    assert out.shape == (2, 384, 28, 28)


def test_extractor_output_shape_follows_input_size(
    extractor: PatchFeatureExtractor,
) -> None:
    """Vérifie que la grille spatiale s'adapte à la taille d'entrée (256 / 8 = 32)."""
    x = torch.randn(2, 3, 256, 256)

    out = extractor(x)

    assert out.shape == (2, 384, 32, 32)


def test_extractor_stays_in_eval_mode(extractor: PatchFeatureExtractor) -> None:
    """Vérifie que l'extracteur et ses sous-modules restent en mode eval après .train()."""
    extractor.train()

    assert all(not m.training for m in extractor.modules())


def test_extractor_has_no_gradients(extractor: PatchFeatureExtractor) -> None:
    """Vérifie qu'aucun paramètre ni aucune sortie ne requiert de gradient."""
    x = torch.randn(2, 3, 224, 224)

    out = extractor(x)

    assert out.requires_grad is False
    assert all(not p.requires_grad for p in extractor.parameters())


def test_extractor_is_independent_of_batch(
    extractor: PatchFeatureExtractor,
) -> None:
    """Vérifie que les vecteurs d'une image ne dépendent pas des autres images du batch."""
    x = torch.randn(4, 3, 224, 224)

    alone = extractor(x[:1])
    in_batch = extractor(x)[:1]

    torch.testing.assert_close(alone, in_batch)
