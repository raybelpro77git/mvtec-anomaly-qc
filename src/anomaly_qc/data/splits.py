import random


def split_files(
    files: list[str], val_frac: float, test_frac: float, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Mélange les fichiers et les répartit en (train, val, test)."""
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac > 1:
        raise ValueError(
            f"Proportions invalides : val_frac={val_frac} et test_frac={test_frac} "
            "doivent être positifs ou nuls et leur somme ne doit pas dépasser 1."
        )

    shuffled = sorted(files)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_val = round(len(shuffled) * val_frac)
    n_test = round(len(shuffled) * test_frac)

    val = sorted(shuffled[:n_val])
    test = sorted(shuffled[n_val : n_val + n_test])
    train = sorted(shuffled[n_val + n_test :])

    return train, val, test