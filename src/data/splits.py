from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def create_three_way_split(
    dataset_size: int,
    seed: int,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> dict[str, np.ndarray]:
    if dataset_size < 10:
        raise ValueError("dataset_size must be at least 10")
    if not 0.0 < train_fraction < 1.0 or not 0.0 < val_fraction < 1.0:
        raise ValueError("train_fraction and val_fraction must be in (0, 1)")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction and val_fraction leave no test set")

    n_train = int(round(dataset_size * train_fraction))
    n_val = int(round(dataset_size * val_fraction))
    n_test = dataset_size - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("The split leaves an empty partition")

    permutation = torch.randperm(
        dataset_size,
        generator=torch.Generator().manual_seed(seed),
    ).numpy()

    return {
        "train": permutation[:n_train],
        "val": permutation[n_train:n_train + n_val],
        "test": permutation[n_train + n_val:],
    }


def save_split(path: str | Path, split: dict[str, np.ndarray], seed: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        train=split["train"],
        val=split["val"],
        test=split["test"],
        seed=np.asarray(seed),
    )


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    with np.load(path) as data:
        return {name: data[name].copy() for name in ("train", "val", "test")}
