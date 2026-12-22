"""Tests de PatchCore : extracteur, banque, coreset, cartes et scores."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from anomaly_qc.models.patchcore import (
    PatchFeatureExtractor,
    anomaly_maps,
    build_memory_bank,
    greedy_coreset,
    localize_images,
    score_images,
    upsample_maps,
)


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


def test_coreset_returns_k_distinct_indices() -> None:
    """Vérifie le nombre, l'unicité, les bornes et le dtype des indices renvoyés."""
    torch.manual_seed(0)
    bank = torch.randn(100, 8)
    indices, _ = greedy_coreset(bank, ratio=0.1, device=torch.device("cpu"))

    assert len(indices) == 10
    assert len(set(indices.tolist())) == 10
    assert indices.dtype == torch.long
    assert (indices >= 0).all() and (indices < 100).all()


def test_coreset_keeps_the_outlier() -> None:
    """Vérifie que l'algorithme k-center conserve un vecteur très éloigné (outlier)."""
    torch.manual_seed(0)
    cluster = torch.randn(50, 8) * 0.01
    outlier = torch.full((1, 8), 100.0)
    bank = torch.cat([cluster, outlier])  # l'outlier est à la position 50

    indices, _ = greedy_coreset(bank, ratio=0.04, device=torch.device("cpu"))

    assert len(indices) == 2
    assert 50 in indices.tolist()


def test_coreset_radius_matches_definition() -> None:
    """Vérifie que le rayon retourné correspond à la distance max au représentant le plus proche."""
    torch.manual_seed(0)
    bank = torch.randn(40, 8)
    indices, radius = greedy_coreset(bank, ratio=0.2, device=torch.device("cpu"))

    distances = torch.cdist(bank, bank[indices])  # (n, k)
    expected = distances.min(dim=1).values.max().item()

    assert radius == pytest.approx(expected)


def test_coreset_full_ratio_selects_everything() -> None:
    """Vérifie qu'avec ratio=1.0, tous les indices sont sélectionnés et le rayon vaut 0."""
    torch.manual_seed(0)
    n = 20
    bank = torch.randn(n, 8)
    indices, radius = greedy_coreset(bank, ratio=1.0, device=torch.device("cpu"))

    torch.testing.assert_close(indices.sort().values, torch.arange(n))
    assert radius == pytest.approx(0.0, abs=1e-5)


def test_coreset_is_reproducible() -> None:
    """Vérifie que deux appels avec la même seed produisent exactement les mêmes indices."""
    torch.manual_seed(0)
    bank = torch.randn(50, 8)
    indices_1, radius_1 = greedy_coreset(
        bank, ratio=0.2, device=torch.device("cpu"), seed=42
    )
    indices_2, radius_2 = greedy_coreset(
        bank, ratio=0.2, device=torch.device("cpu"), seed=42
    )

    torch.testing.assert_close(indices_1, indices_2)
    assert radius_1 == pytest.approx(radius_2)


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.5])
def test_coreset_rejects_invalid_ratio(ratio: float) -> None:
    """Vérifie qu'une ValueError est levée si ratio n'est pas dans ]0, 1]."""
    torch.manual_seed(0)
    bank = torch.randn(20, 8)

    with pytest.raises(ValueError, match="ratio"):
        greedy_coreset(bank, ratio=ratio, device=torch.device("cpu"))


def test_anomaly_maps_shape() -> None:
    """Vérifie que la carte d'anomalie a la forme (B, H, W) = (2, 4, 4)."""
    torch.manual_seed(0)
    features = torch.randn(2, 8, 4, 4)
    memory = torch.randn(10, 8)

    maps = anomaly_maps(features, memory)

    assert maps.shape == (2, 4, 4)


def test_anomaly_maps_zero_for_known_patches() -> None:
    """Vérifie que la distance vaut 0 si tous les patchs de l'image sont dans le coreset."""
    torch.manual_seed(0)
    features = torch.randn(2, 8, 4, 4)
    memory = features.permute(0, 2, 3, 1).reshape(-1, 8)

    maps = anomaly_maps(features, memory)

    # Au-delà de 25 lignes, cdist calcule ‖x‖² + ‖y‖² − 2 x·y : l'erreur
    # d'arrondi sur le carré, amplifiée par la racine, peut atteindre 1e-3.
    torch.testing.assert_close(maps, torch.zeros(2, 4, 4), atol=1e-2, rtol=0)


def test_anomaly_maps_independent_of_chunk_size() -> None:
    """Vérifie que le découpage en morceaux ne modifie pas le résultat."""
    torch.manual_seed(0)
    features = torch.randn(2, 8, 4, 4)
    memory = torch.randn(10, 8)

    maps_chunked = anomaly_maps(features, memory, chunk_size=3)
    maps_full = anomaly_maps(features, memory, chunk_size=1000)

    torch.testing.assert_close(maps_chunked, maps_full)


def test_anomaly_maps_locates_the_anomaly() -> None:
    """Vérifie que le maximum de la carte se trouve exactement à la position de l'anomalie."""
    torch.manual_seed(0)
    features = torch.zeros(2, 8, 4, 4)
    features[1, :, 2, 3] = 10.0
    memory = torch.randn(10, 8) * 0.01

    maps = anomaly_maps(features, memory)

    assert maps.argmax().item() == 1 * 16 + 2 * 4 + 3


def test_anomaly_maps_rejects_channel_mismatch() -> None:
    """Vérifie qu'une ValueError est levée si features et memory n'ont pas le même nombre de canaux."""
    torch.manual_seed(0)
    features = torch.randn(2, 8, 4, 4)
    memory = torch.randn(10, 6)

    with pytest.raises(ValueError, match="canaux"):
        anomaly_maps(features, memory)


def test_score_images_matches_anomaly_maps(extractor: PatchFeatureExtractor) -> None:
    """Vérifie que score_images renvoie le maximum de chaque carte et conserve l'ordre."""
    torch.manual_seed(0)
    images = torch.randn(3, 3, 64, 64)
    labels_tensor = torch.tensor([0, 1, 0])
    loader = DataLoader(TensorDataset(images, labels_tensor), batch_size=2)
    memory = torch.randn(10, 384)

    scores, labels = score_images(extractor, memory, loader, torch.device("cpu"))
    expected = anomaly_maps(extractor(images), memory).amax(dim=(1, 2)).tolist()

    assert scores == pytest.approx(expected, rel=1e-4)
    assert labels == [0, 1, 0]


def test_upsample_maps_shape() -> None:
    """Vérifie la forme de sortie pour la taille par défaut et une autre taille."""
    torch.manual_seed(0)
    maps = torch.randn(2, 28, 28)

    assert upsample_maps(maps).shape == (2, 224, 224)
    assert upsample_maps(maps, size=56).shape == (2, 56, 56)


def test_upsample_maps_keeps_constant_maps() -> None:
    """Vérifie qu'une carte constante le reste (y compris sur les bords)."""
    maps = torch.full((1, 28, 28), 3.0)

    out = upsample_maps(maps)

    torch.testing.assert_close(out, torch.full((1, 224, 224), 3.0))


def test_upsample_maps_keeps_the_anomaly_location() -> None:
    """Vérifie que le maximum reste dans le bloc 8×8 de la case d'origine."""
    maps = torch.zeros(1, 28, 28)
    maps[0, 5, 10] = 10.0

    out = upsample_maps(maps)

    row, col = divmod(out[0].argmax().item(), 224)
    assert row // 8 == 5 and col // 8 == 10


def test_upsample_maps_blur_spreads_a_spike() -> None:
    """Vérifie que le flou gaussien étale le pic (max plus faible qu'à sigma=0)."""
    maps = torch.zeros(1, 28, 28)
    maps[0, 5, 10] = 10.0

    blurred = upsample_maps(maps, sigma=4.0)
    unblurred = upsample_maps(maps, sigma=0.0)

    assert blurred.max() < unblurred.max()


def test_localize_images_shapes(
    extractor: PatchFeatureExtractor,
    dummy_batch: tuple[torch.Tensor, DataLoader],
) -> None:
    """Vérifie les formes des cartes, scores et étiquettes, y compris le dernier batch incomplet."""
    torch.manual_seed(0)
    memory = torch.randn(10, 384)
    device = torch.device("cpu")

    _, loader = dummy_batch

    heatmaps, scores, labels = localize_images(
        extractor, memory, loader, device, size=64
    )

    assert heatmaps.shape == (3, 64, 64)
    assert len(scores) == 3
    assert len(labels) == 3


def test_localize_images_scores_match_score_images(
    extractor: PatchFeatureExtractor,
    dummy_batch: tuple[torch.Tensor, DataLoader],
) -> None:
    """Garantit que les scores et étiquettes de la V3 sont identiques à ceux de la V2."""
    torch.manual_seed(0)
    memory = torch.randn(10, 384)
    device = torch.device("cpu")

    _, loader = dummy_batch

    _, loc_scores, loc_labels = localize_images(
        extractor, memory, loader, device, size=64
    )
    ref_scores, ref_labels = score_images(extractor, memory, loader, device)

    assert loc_scores == pytest.approx(ref_scores, rel=1e-4)
    assert loc_labels == ref_labels


def test_localize_images_rejects_empty_loader(
    extractor: PatchFeatureExtractor,
) -> None:
    """Vérifie qu'un DataLoader vide lève bien une ValueError."""
    torch.manual_seed(0)
    memory = torch.randn(10, 384)
    device = torch.device("cpu")
    empty_dataset = TensorDataset(
        torch.empty(0, 3, 64, 64), torch.empty(0, dtype=torch.long)
    )
    empty_loader = DataLoader(empty_dataset, batch_size=2)

    with pytest.raises(ValueError, match="vide"):
        localize_images(extractor, memory, empty_loader, device, size=64)
