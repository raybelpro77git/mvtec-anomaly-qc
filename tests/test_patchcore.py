"""Tests de PatchCore : extracteur de patchs et banque de mémoire."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from anomaly_qc.models.patchcore import PatchFeatureExtractor, build_memory_bank


@pytest.fixture(scope="module")
def extractor() -> PatchFeatureExtractor:
    """Un extracteur partagé par tous les tests du fichier."""
    return PatchFeatureExtractor(pretrained=False)


@pytest.fixture
def dummy_batch() -> tuple[torch.Tensor, DataLoader]:
    """Renvoie 3 images aléatoires 64×64 et le DataLoader correspondant (batch_size=2)."""
    images = torch.randn(3, 3, 64, 64)
    labels = torch.zeros(3, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    return images, loader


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


def test_memory_bank_shape(
    extractor: PatchFeatureExtractor, dummy_batch: tuple[torch.Tensor, DataLoader]
) -> None:
    """Vérifie la forme (3 × 8 × 8, 384) = (192, 384) avec un dernier batch incomplet."""
    _, loader = dummy_batch

    bank = build_memory_bank(extractor, loader, torch.device("cpu"))

    assert bank.shape == (192, 384)


def test_memory_bank_rows_are_patch_vectors(
    extractor: PatchFeatureExtractor,
    dummy_batch: tuple[torch.Tensor, DataLoader],
) -> None:
    """Vérifie qu'une ligne donnée correspond bien aux 384 canaux d'un même patch."""
    images, loader = dummy_batch

    features = extractor(images)
    bank = build_memory_bank(extractor, loader, torch.device("cpu"))

    index = 1 * 64 + 2 * 8 + 5  # image 1, puis 2 lignes de 8 patchs, puis colonne 5
    torch.testing.assert_close(bank[index], features[1, :, 2, 5])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="nécessite un GPU")
def test_memory_bank_is_on_cpu(dummy_batch: tuple[torch.Tensor, DataLoader]) -> None:
    """Calculée sur le GPU, la banque est quand même ramenée sur le CPU."""
    _, loader = dummy_batch
    device = torch.device("cuda")
    gpu_extractor = PatchFeatureExtractor(pretrained=False).to(device)

    bank = build_memory_bank(gpu_extractor, loader, device)

    assert bank.device.type == "cpu"


def test_memory_bank_rejects_empty_loader(
    extractor: PatchFeatureExtractor,
) -> None:
    """Vérifie qu'une ValueError est levée si le loader ne contient aucune image."""
    images = torch.empty(0, 3, 64, 64)
    labels = torch.empty(0, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)

    with pytest.raises(ValueError, match="vide"):
        build_memory_bank(extractor, loader, torch.device("cpu"))
