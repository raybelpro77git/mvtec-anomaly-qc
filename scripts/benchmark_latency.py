"""Benchmark de latence CPU du pipeline PatchCore, étape par étape.

Mesure sur CPU le temps d'exécution médian et le 95e centile (p95) de chaque
étape d'inférence (prétraitement, extraction, distances, agrandissement/flou,
rendu PNG) ainsi que le temps total, sur une vraie image MVTec par catégorie.

Attention : ces mesures dépendent fortement du matériel (CPU, mémoire, nombre de
threads, charge du système) et ne sont comparables qu'à machine et réglages
identiques.
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from anomaly_qc.data.transforms import build_transforms
from anomaly_qc.deployment.artifacts import load_category_artifacts
from anomaly_qc.deployment.rendering import heatmap_to_png
from anomaly_qc.evaluation.latency import measure_latency, summarize_latency
from anomaly_qc.models.patchcore import (
    PatchFeatureExtractor,
    anomaly_maps,
    upsample_maps,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATEGORIES = ["carpet", "hazelnut", "screw"]


def parse_args() -> argparse.Namespace:
    """Parse les arguments en ligne de commande du benchmark.

    Returns:
        Les arguments analysés (chemins, catégories, répétitions, threads et
        fichier de sortie).
    """
    parser = argparse.ArgumentParser(
        description="Chronomètre chaque étape du pipeline PatchCore sur CPU."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=REPO_ROOT / "artifacts",
        help="Dossier contenant les artefacts de chaque catégorie.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "mvtec_ad",
        help="Dossier racine du jeu de données MVTec AD.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="Catégories à mesurer (ex. carpet hazelnut screw).",
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=5,
        help="Nombre d'appels d'échauffement non mesurés par étape.",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=30,
        help="Nombre d'appels mesurés par étape.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Nombre de threads CPU pour PyTorch (défaut : réglage PyTorch).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "latency_baseline.csv",
        help="Fichier CSV où écrire les résultats.",
    )
    return parser.parse_args()


def benchmark_category(
    category: str,
    extractor: PatchFeatureExtractor,
    artifacts_dir: Path,
    data_root: Path,
    *,
    n_warmup: int,
    n_runs: int,
) -> list[dict[str, float | int | str]]:
    """Chronomètre, affiche et renvoie les 5 étapes + le total pour une catégorie.

    Chaque étape reçoit la sortie de la précédente préparée une seule fois
    avant la mesure, afin d'isoler son coût réel.

    Args:
        category: Nom de la catégorie MVTec à mesurer.
        extractor: Extracteur de features déjà chargé sur CPU.
        artifacts_dir: Dossier contenant les artefacts des catégories.
        data_root: Dossier racine de MVTec AD.
        n_warmup: Nombre d'appels d'échauffement.
        n_runs: Nombre d'appels mesurés.

    Returns:
        Une ligne par étape, prête à écrire en CSV.
    """
    device = torch.device("cpu")
    memory, config = load_category_artifacts(artifacts_dir / category, device=device)
    bank_size = int(memory.shape[0])
    image_path = data_root / category / "test" / "good" / "000.png"
    image_size = int(config["image_size"])
    gaussian_sigma = float(config["heatmap_sigma"])
    vmin = float(config["heatmap_vmin"])
    vmax = float(config["heatmap_vmax"])

    transform = build_transforms(train=False, image_size=image_size)

    def run_preprocess() -> torch.Tensor:
        """Décode l'image, la transforme et renvoie un lot de taille 1."""
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
        return transform(rgb).unsqueeze(0).to(device)

    # Préparation unique des entrées pour isoler chaque étape.
    x = run_preprocess()
    features = extractor(x)
    maps = anomaly_maps(features, memory)
    heatmap = upsample_maps(maps, size=image_size, sigma=gaussian_sigma)[0].numpy()

    def run_total() -> bytes:
        """Enchaîne les cinq étapes, comme une vraie prédiction."""
        tensor = run_preprocess()
        feats = extractor(tensor)
        raw_maps = anomaly_maps(feats, memory)
        smooth_maps = upsample_maps(raw_maps, size=image_size, sigma=gaussian_sigma)
        return heatmap_to_png(smooth_maps[0].numpy(), vmin, vmax)

    steps = [
        ("preprocess", run_preprocess),
        ("extract", lambda: extractor(x)),
        ("distances", lambda: anomaly_maps(features, memory)),
        (
            "upsample",
            lambda: upsample_maps(maps, size=image_size, sigma=gaussian_sigma),
        ),
        ("render", lambda: heatmap_to_png(heatmap, vmin, vmax)),
        ("total", run_total),
    ]

    print(f"\n=== {category} (banque : {bank_size} patchs) ===")
    print(f"{'Étape':<12} {'Médiane (ms)':>14} {'p95 (ms)':>12}")
    print("-" * 40)

    rows: list[dict[str, float | int | str]] = []

    for name, fn in steps:
        times = measure_latency(fn, n_warmup=n_warmup, n_runs=n_runs)
        stats = summarize_latency(times)
        print(f"{name:<12} {stats['median_ms']:>14.2f} {stats['p95_ms']:>12.2f}")
        rows.append(
            {
                "category": category,
                "bank_size": bank_size,
                "step": name,
                "median_ms": round(stats["median_ms"], 3),
                "p95_ms": round(stats["p95_ms"], 3),
            }
        )

    return rows


def main() -> None:
    """Point d'entrée du script de benchmark."""
    args = parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    threads = torch.get_num_threads()
    print(f"Threads CPU PyTorch : {threads}")

    device = torch.device("cpu")
    extractor = PatchFeatureExtractor().to(device)
    extractor.eval()

    all_rows: list[dict[str, float | int | str]] = []

    # inference_mode désactive le suivi des gradients, comme en production.
    with torch.inference_mode():
        for category in args.categories:
            rows = benchmark_category(
                category,
                extractor,
                args.artifacts_dir,
                args.data_root,
                n_warmup=args.n_warmup,
                n_runs=args.n_runs,
            )
            all_rows.extend(rows)

    # Enregistre le nombre de threads pour rendre les comparaisons fiables.
    for row in all_rows:
        row["threads"] = threads

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nRésultats écrits dans : {args.output}")


if __name__ == "__main__":
    main()
