"""Génère une figure d'analyse des cartes de chaleur PatchCore sur un fold.

Affiche aussi, pour chaque image défectueuse, le score, le statut, la distance
du pic et les régions oubliées. La figure part dans reports/figures/ : en PNG à
150 dpi par défaut pour l'analyse, en JPEG à 100 dpi pour le README
(--format jpg --dpi 100).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anomaly_qc.data.masks import load_masks
from anomaly_qc.evaluation.localization import defect_regions, peak_distances
from anomaly_qc.models.patchcore import PatchFeatureExtractor, localize_images
from anomaly_qc.training.patchcore_pipeline import (
    build_category_memory,
    make_eval_loader,
)
from anomaly_qc.visualization import heatmap_figure

REPO_ROOT = Path(__file__).resolve().parent.parent
HEATMAP_SIZE = 224
BLUR_SIGMA = 4.0


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Affiche les cartes de chaleur PatchCore pour un fold donné."
    )
    parser.add_argument(
        "--category",
        required=True,
        help="Catégorie MVTec AD (ex. carpet).",
    )
    parser.add_argument(
        "--held-out",
        required=True,
        help="Type de défaut mis de côté pour ce fold (ex. thread).",
    )
    parser.add_argument(
        "--set",
        dest="set_name",
        default="test_unseen",
        help="Ensemble à évaluer (défaut : test_unseen).",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=6,
        help="Nombre de lignes dans la figure (défaut : 6, minimum : 3).",
    )
    parser.add_argument(
        "--max-fpr",
        type=float,
        default=0.05,
        help="Taux de fausses alarmes pour le seuil (défaut : 0.05).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "data" / "mvtec_ad",
        help="Dossier racine des images MVTec AD.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=REPO_ROOT / "splits",
        help="Dossier contenant les fichiers JSON des folds.",
    )
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=0.1,
        help="Part de la banque de mémoire gardée dans le coreset (défaut : 0.1).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "figures",
        help="Dossier de sortie pour la figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Résolution de la figure en points par pouce (défaut : 150).",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=["png", "jpg"],
        default="png",
        help="Format : png (sans perte) ou jpg (plus léger, pour le README).",
    )

    args = parser.parse_args()
    if args.n_rows < 3:
        parser.error(
            "--n-rows doit être au moins 3 (cas bien signalé + normale + au moins 1 défaut)."
        )
    return args


def main() -> None:
    """Calcule les cartes de chaleur d'un fold, affiche le résumé et enregistre la figure."""
    args = parse_args()

    # 1. Trouver le fold
    fold_path = args.splits_dir / args.category / f"fold_{args.held_out}.json"
    if not fold_path.is_file():
        raise FileNotFoundError(f"Fichier de fold introuvable : {fold_path}")

    # 2. Construire la banque, les cartes et charger les masques
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchFeatureExtractor().to(device)
    memory, _ = build_category_memory(
        args.root, fold_path, extractor, device, ratio=args.coreset_ratio
    )
    samples, loader = make_eval_loader(
        args.root, fold_path, [args.set_name], device, batch_size=32, num_workers=4
    )
    heatmaps, scores, labels = localize_images(
        extractor,
        memory,
        loader,
        device,
        size=HEATMAP_SIZE,
        sigma=BLUR_SIGMA,
    )
    masks = load_masks(args.root, samples, size=HEATMAP_SIZE)

    # 3. Calculer le seuil au centile (1 - max_fpr) des pixels normaux
    normal_pixels = heatmaps[~masks].numpy()
    threshold = float(np.quantile(normal_pixels, 1 - args.max_fpr))

    # 4. Pour chaque image défectueuse : signalée ou non, distance du pic et régions
    distances = peak_distances(heatmaps, masks)
    defect_indices = [i for i, label in enumerate(labels) if label == 1]
    normal_indices = [i for i, label in enumerate(labels) if label == 0]

    detected = {
        i: bool(heatmaps[i][masks[i]].max() >= threshold) for i in defect_indices
    }

    # Pour chaque image défectueuse : (taille en pixels, signalée ?) de chaque région
    region_stats: dict[int, list[tuple[int, bool]]] = {}
    for i in defect_indices:
        flat = heatmaps[i].flatten().numpy()
        regions = defect_regions(masks[i : i + 1])
        region_stats[i] = [
            (len(region), bool(flat[region].max() >= threshold)) for region in regions
        ]

    n_hit_regions = {i: sum(hit for _, hit in region_stats[i]) for i in defect_indices}

    # 5. Afficher le tableau dans le terminal et les résumés
    print(
        f"{'Fichier':<35} | {'Score':>7} | {'Statut':<12} | "
        f"{'Dist. pic':>10} | {'Régions':>7} | {'Oubliées (px)'}"
    )
    print("-" * 100)
    for i in defect_indices:
        path, _ = samples[i]
        rel_name = f"{Path(path).parent.name}/{Path(path).stem}"
        statut = "signalée" if detected[i] else "non signalée"
        stats = region_stats[i]
        regions_str = f"{n_hit_regions[i]}/{len(stats)}"
        missed_sizes = [str(size) for size, hit in stats if not hit]
        missed_str = ", ".join(missed_sizes) if missed_sizes else "—"
        print(
            f"{rel_name:<35} | {scores[i]:>7.3f} | {statut:<12} | "
            f"{distances[i]:>7.1f} px | {regions_str:>7} | {missed_str}"
        )

    missed_indices = [i for i in defect_indices if not detected[i]]
    hit_indices = [i for i in defect_indices if detected[i]]

    median_hit = f"{np.median(distances[hit_indices]):.1f} px" if hit_indices else "n/a"
    median_missed = (
        f"{np.median(distances[missed_indices]):.1f} px" if missed_indices else "n/a"
    )
    print("-" * 100)
    print(
        f"Images non signalées : {len(missed_indices)}/{len(defect_indices)} | "
        f"Médiane dist. pic — signalées : {median_hit} | non signalées : {median_missed}"
    )

    # Résumé par région
    hit_sizes = [size for i in defect_indices for size, hit in region_stats[i] if hit]
    missed_sizes_all = [
        size for i in defect_indices for size, hit in region_stats[i] if not hit
    ]
    total_regions = len(hit_sizes) + len(missed_sizes_all)
    region_rate = len(hit_sizes) / total_regions if total_regions else 0.0
    median_hit_size = f"{np.median(hit_sizes):.0f} px" if hit_sizes else "n/a"
    median_missed_size = (
        f"{np.median(missed_sizes_all):.0f} px" if missed_sizes_all else "n/a"
    )
    print(
        f"Régions signalées : {len(hit_sizes)}/{total_regions} ({region_rate:.3f}) | "
        f"Médiane taille — signalées : {median_hit_size} | oubliées : {median_missed_size}"
    )

    # 6. Choisir les lignes de la figure : non signalées, puis partiellement signalées
    partial_indices = [
        i for i in hit_indices if not all(hit for _, hit in region_stats[i])
    ]
    full_hit_indices = [
        i for i in hit_indices if all(hit for _, hit in region_stats[i])
    ]

    selected_indices = (missed_indices + partial_indices)[: max(0, args.n_rows - 2)]
    if full_hit_indices:
        selected_indices.append(full_hit_indices[0])
    if normal_indices:
        hardest_normal = max(normal_indices, key=lambda i: scores[i])
        selected_indices.append(hardest_normal)

    # 7. Charger les images originales avec PIL (sans normalisation ImageNet)
    images_to_plot: list[np.ndarray] = []
    masks_to_plot: list[np.ndarray] = []
    heatmaps_to_plot: list[np.ndarray] = []
    titles: list[str] = []

    for i in selected_indices:
        path, label = samples[i]
        rel_name = f"{Path(path).parent.name}/{Path(path).stem}"
        img = (
            Image.open(args.root / path)
            .convert("RGB")
            .resize((HEATMAP_SIZE, HEATMAP_SIZE))
        )
        images_to_plot.append(np.array(img))
        masks_to_plot.append(masks[i].numpy())
        heatmaps_to_plot.append(heatmaps[i].numpy())

        if label == 0:
            titles.append(f"{rel_name} · normale (score {scores[i]:.2f})")
        else:
            statut = "signalée" if detected[i] else "non signalée"
            stats = region_stats[i]
            titles.append(
                f"{rel_name} · {statut} · régions {n_hit_regions[i]}/{len(stats)} · "
                f"pic à {distances[i]:.0f} px"
            )

    # 8. Fixer l'échelle commune à partir des pixels normaux et du max global
    vmin = float(np.median(normal_pixels))
    vmax = float(heatmaps.max().item())

    # 9. Dessiner et enregistrer la figure
    fig = heatmap_figure(
        images_to_plot,
        masks_to_plot,
        heatmaps_to_plot,
        titles,
        vmin=vmin,
        vmax=vmax,
        threshold=threshold,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"heatmaps_{args.category}_{args.held_out}.{args.fmt}"
    # Le JPEG perd un peu de détail mais divise la taille par 10 environ sur les
    # textures ; qualité 85 = pas de différence visible à l'écran.
    save_kwargs = {"pil_kwargs": {"quality": 85}} if args.fmt == "jpg" else {}
    fig.savefig(out_path, dpi=args.dpi, **save_kwargs)
    print(f"Figure enregistrée dans : {out_path}")


if __name__ == "__main__":
    main()
