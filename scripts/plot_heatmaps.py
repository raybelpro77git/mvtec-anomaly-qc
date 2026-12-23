"""Génère une figure d'analyse des cartes de chaleur PatchCore sur un fold."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anomaly_qc.data.masks import load_masks
from anomaly_qc.evaluation.localization import peak_distances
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
        help="Nombre de lignes dans la figure (défaut : 6).",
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
    return parser.parse_args()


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

    # 4. Pour chaque image défectueuse : signalée ou non, et distance du pic
    distances = peak_distances(heatmaps, masks)
    defect_indices = [i for i, label in enumerate(labels) if label == 1]
    normal_indices = [i for i, label in enumerate(labels) if label == 0]

    detected = {
        i: bool(heatmaps[i][masks[i]].max() >= threshold) for i in defect_indices
    }

    # 5. Afficher le tableau dans le terminal et le résumé des médianes
    print(f"{'Fichier':<35} | {'Score':>7} | {'Statut':<12} | {'Dist. pic':>10}")
    print("-" * 73)
    for i in defect_indices:
        path, _ = samples[i]
        rel_name = f"{Path(path).parent.name}/{Path(path).stem}"
        statut = "signalée" if detected[i] else "non signalée"
        print(
            f"{rel_name:<35} | {scores[i]:>7.3f} | {statut:<12} | {distances[i]:>7.1f} px"
        )

    missed_indices = [i for i in defect_indices if not detected[i]]
    hit_indices = [i for i in defect_indices if detected[i]]

    median_hit = f"{np.median(distances[hit_indices]):.1f} px" if hit_indices else "n/a"
    median_missed = (
        f"{np.median(distances[missed_indices]):.1f} px" if missed_indices else "n/a"
    )
    print("-" * 73)
    print(
        f"Non signalées : {len(missed_indices)}/{len(defect_indices)} | "
        f"Médiane dist. pic — signalées : {median_hit} | non signalées : {median_missed}"
    )

    # 6. Choisir les lignes de la figure
    selected_indices: list[int] = list(missed_indices[: max(0, args.n_rows - 2)])
    if hit_indices:
        selected_indices.append(hit_indices[0])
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
            titles.append(f"{rel_name} · {statut} · pic à {distances[i]:.0f} px")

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
    out_path = args.out_dir / f"heatmaps_{args.category}_{args.held_out}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Figure enregistrée dans : {out_path}")


if __name__ == "__main__":
    main()
