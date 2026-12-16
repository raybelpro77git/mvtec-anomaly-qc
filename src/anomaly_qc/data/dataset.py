import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def load_samples(split_path: Path, set_names: list[str]) -> list[tuple[str, int]]:
    """Lit un fold et renvoie les couples (chemin, étiquette) des ensembles demandés."""
    with open(split_path, encoding="utf-8") as f:
        data = json.load(f)

    samples: list[tuple[str, int]] = []
    for set_name in set_names:
        if set_name not in data or not isinstance(data[set_name], list):
            available = ", ".join(
                sorted(k for k, v in data.items() if isinstance(v, list))
            )
            raise ValueError(
                f"Ensemble inconnu '{set_name}'. Ensembles disponibles : {available}"
            )

        for rel_path in data[set_name]:
            label = 0 if "/good/" in rel_path else 1
            samples.append((rel_path, label))

    return samples


class MVTecDataset(Dataset):
    """Charge les images d'une liste de couples (chemin, étiquette)."""

    def __init__(self, root: Path, samples: list[tuple[str, int]], transform=None):

        self.root = root

        self.samples = samples

        self.transform = transform

    def __len__(self) -> int:

        return len(self.samples)

    def __getitem__(self, idx: int):

        rel_path, label = self.samples[idx]

        with Image.open(self.root / rel_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
