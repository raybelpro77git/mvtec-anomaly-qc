import json
from pathlib import Path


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