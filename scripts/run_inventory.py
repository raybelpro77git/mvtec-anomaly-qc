"""Point d'entrée en ligne de commande pour générer l'inventaire MVTec AD."""

import argparse
from pathlib import Path

from anomaly_qc.data.inventory import build_inventory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Génère l'inventaire du dataset MVTec AD."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/mvtec_ad"),
        help="Dossier racine du dataset (défaut : data/mvtec_ad).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["carpet", "hazelnut", "screw"],
        help="Catégories à inventorier (défaut : carpet hazelnut screw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/inventory.csv"),
        help="Chemin du fichier CSV de sortie (défaut : reports/inventory.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = build_inventory(args.root, args.categories)

    print(df.to_string(index=False))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Inventaire écrit dans {args.output}")


if __name__ == "__main__":
    main()
