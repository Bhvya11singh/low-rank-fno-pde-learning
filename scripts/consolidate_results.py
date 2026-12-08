
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.splits import load_split


SEEDS = (42, 123, 2026)
RANKS = ("001", "005", "010", "020")

EXPECTED_EXPERIMENTS = (
    {f"fno_dense_seed{seed}" for seed in SEEDS}
    | {
        f"tfno_rank{rank}_seed{seed}"
        for rank in RANKS
        for seed in SEEDS
    }
)


def sample_std(values: list[float]) -> float:
    """Calculate sample standard deviation."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def verify_splits(split_dir: Path) -> dict:
    """Verify split sizes, disjointness, and complete index coverage."""

    split_results = {}

    for split_path in sorted(split_dir.glob("*.npz")):
        split = load_split(split_path)

        sets = {
            name: set(split[name].tolist())
            for name in ("train", "val", "test")
        }

        all_indices = set.union(*sets.values())

        result = {
            "train": len(sets["train"]),
            "val": len(sets["val"]),
            "test": len(sets["test"]),
            "train_val_disjoint": sets["train"].isdisjoint(sets["val"]),
            "train_test_disjoint": sets["train"].isdisjoint(sets["test"]),
            "val_test_disjoint": sets["val"].isdisjoint(sets["test"]),
            "all_indices_present": (
                len(all_indices) == 300
                and all_indices == set(range(300))
            ),
        }

        if not all(result[key] for key in (
            "train_val_disjoint",
            "train_test_disjoint",
            "val_test_disjoint",
            "all_indices_present",
        )):
            raise RuntimeError(f"Invalid data split: {split_path.name}")

        if (
            result["train"] != 210
            or result["val"] != 45
            or result["test"] != 45
        ):
            raise RuntimeError(f"Unexpected split sizes: {split_path.name}")

        split_results[split_path.name] = result

    for seed in SEEDS:
        expected_name = f"darcy32_seed{seed}.npz"
        if expected_name not in split_results:
            raise RuntimeError(f"Missing split file: {expected_name}")

    return split_results


def load_experiment_results(runs_dir: Path) -> list[dict]:
    """Load only the 15 intended experiment evaluations."""

    rows = []

    for evaluation_path in sorted(runs_dir.glob("*/evaluation.json")):

        experiment = evaluation_path.parent.name

        # Exclude legacy runs/fno and runs/tfno.
        if experiment not in EXPECTED_EXPERIMENTS:
            continue

        config_path = evaluation_path.parent / "config.json"
        history_path = evaluation_path.parent / "history.json"
        checkpoint_path = evaluation_path.parent / "best.pt"

        if not config_path.exists():
            raise RuntimeError(f"Missing config: {experiment}")

        if not history_path.exists():
            raise RuntimeError(f"Missing history: {experiment}")

        if not checkpoint_path.exists():
            raise RuntimeError(f"Missing checkpoint: {experiment}")

        evaluation = json.loads(
            evaluation_path.read_text(encoding="utf-8")
        )

        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        history = json.loads(
            history_path.read_text(encoding="utf-8")
        )

        model = evaluation["model"]
        seed = int(evaluation["seed"])

        if seed not in SEEDS:
            raise RuntimeError(f"Unexpected seed in {experiment}")

        if evaluation["test_samples"] != 45:
            raise RuntimeError(
                f"Expected 45 test samples in {experiment}, "
                f"found {evaluation['test_samples']}"
            )

        expected_split = f"data/splits/darcy32_seed{seed}.npz"

        actual_split = Path(evaluation["split_path"]).as_posix()

        if actual_split.replace("\\", "/") != expected_split:
            raise RuntimeError(
                f"Wrong test split in {experiment}: {actual_split}"
            )

        rank = None if model == "fno" else float(evaluation["rank"])

        if model == "fno":
            expected_name = f"fno_dense_seed{seed}"
        else:
            rank_label = f"{int(round(rank * 100)):03d}"
            expected_name = f"tfno_rank{rank_label}_seed{seed}"

        if experiment != expected_name:
            raise RuntimeError(
                f"Experiment metadata mismatch: {experiment}"
            )

        validation_values = [
            item["val_relative_l2"]
            for item in history
            if "val_relative_l2" in item
        ]

        row = {
            "experiment": experiment,
            "model": model,
            "rank": "" if rank is None else rank,
            "seed": seed,
            "test_samples": evaluation["test_samples"],
            "test_relative_l2": evaluation["test_relative_l2_mean"],
            "test_relative_l2_std_across_samples": (
                evaluation["test_relative_l2_std"]
            ),
            "test_mse": evaluation["test_mse_mean"],
            "test_mse_std_across_samples": evaluation["test_mse_std"],
            "trainable_parameters": evaluation["trainable_parameters"],
            "checkpoint_bytes": evaluation["checkpoint_bytes"],
            "inference_seconds_per_sample": (
                evaluation["inference_seconds_per_sample"]
            ),
            "peak_gpu_bytes": evaluation.get("peak_gpu_bytes"),
            "training_seconds": config.get("training_seconds"),
            "best_validation_relative_l2": (
                min(validation_values) if validation_values else None
            ),
            "split_path": actual_split,
        }

        rows.append(row)

    actual_experiments = {row["experiment"] for row in rows}

    missing = EXPECTED_EXPERIMENTS - actual_experiments
    unexpected = actual_experiments - EXPECTED_EXPERIMENTS

    if missing or unexpected:
        raise RuntimeError(
            f"Experiment mismatch.\n"
            f"Missing: {sorted(missing)}\n"
            f"Unexpected: {sorted(unexpected)}"
        )

    if len(rows) != 15:
        raise RuntimeError(
            f"Expected 15 experiments, found {len(rows)}"
        )

    # Check exactly one result per model/rank/seed combination.
    combinations = set()

    for row in rows:
        key = (row["model"], row["rank"], row["seed"])

        if key in combinations:
            raise RuntimeError(f"Duplicate experiment: {key}")

        combinations.add(key)

    rows.sort(
        key=lambda row: (
            row["model"],
            float(row["rank"]) if row["rank"] != "" else -1.0,
            row["seed"],
        )
    )

    return rows


def create_summary(rows: list[dict]) -> list[dict]:
    """Calculate mean and sample SD across independent trials."""

    grouped = {}

    for row in rows:
        key = (
            "FNO" if row["model"] == "fno" else "TFNO",
            None if row["model"] == "fno" else float(row["rank"]),
        )

        grouped.setdefault(key, []).append(row)

    fno_members = grouped[("FNO", None)]

    fno_params = fno_members[0]["trainable_parameters"]

    summary = []

    for (model, rank), members in grouped.items():

        if len(members) != 3:
            raise RuntimeError(
                f"{model} rank {rank}: expected 3 seeds, "
                f"found {len(members)}"
            )

        seeds_found = sorted(member["seed"] for member in members)

        if seeds_found != sorted(SEEDS):
            raise RuntimeError(
                f"Incorrect seed coverage for {model}, rank {rank}"
            )

        params = members[0]["trainable_parameters"]

        if any(
            member["trainable_parameters"] != params
            for member in members
        ):
            raise RuntimeError(
                f"Inconsistent parameter count for {model}, rank {rank}"
            )

        inference = [
            member["inference_seconds_per_sample"]
            for member in members
        ]

        checkpoint_sizes = [
            member["checkpoint_bytes"] for member in members
        ]

        training_times = [
            member["training_seconds"]
            for member in members
            if member["training_seconds"] is not None
        ]

        relative_errors = [
            member["test_relative_l2"] for member in members
        ]

        mse_values = [
            member["test_mse"] for member in members
        ]

        summary.append({
            "model": model,
            "rank": rank,
            "seeds": len(members),
            "seed_values": seeds_found,
            "test_relative_l2_mean": float(
                np.mean(relative_errors)
            ),
            "test_relative_l2_std": sample_std(relative_errors),
            "test_mse_mean": float(np.mean(mse_values)),
            "test_mse_std": sample_std(mse_values),
            "trainable_parameters": params,
            "parameter_reduction_percent": (
                (fno_params - params) / fno_params * 100.0
                if model == "TFNO"
                else 0.0
            ),
            "checkpoint_bytes_mean": float(
                np.mean(checkpoint_sizes)
            ),
            "checkpoint_bytes_std": sample_std(checkpoint_sizes),
            "inference_seconds_per_sample_mean": float(
                np.mean(inference)
            ),
            "inference_seconds_per_sample_std": sample_std(inference),
            "training_seconds_mean": (
                float(np.mean(training_times))
                if training_times else None
            ),
            "training_seconds_std": (
                sample_std(training_times)
                if training_times else None
            ),
        })

    summary.sort(
        key=lambda row: (
            -1.0 if row["model"] == "FNO" else row["rank"]
        )
    )

    return summary


def main() -> None:

    root = PROJECT_ROOT
    runs_dir = root / "runs"
    split_dir = root / "data" / "splits"
    experiments_dir = root / "experiments"

    experiments_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: Verifying data splits...")

    split_results = verify_splits(split_dir)

    split_path = experiments_dir / "split_verification.json"

    split_path.write_text(
        json.dumps(split_results, indent=2),
        encoding="utf-8",
    )

    print(f"Verified {len(split_results)} split files.")

    print("\nStep 2: Loading experiment evaluations...")

    rows = load_experiment_results(runs_dir)

    print(f"Verified {len(rows)}/15 experiment evaluations.")

    print("\nStep 3: Writing individual results...")

    csv_path = experiments_dir / "all_results.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {csv_path}")

    print("\nStep 4: Calculating three-seed statistics...")

    summary = create_summary(rows)

    summary_path = experiments_dir / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {summary_path}")

    print("\nStep 5: Final summary")

    for result in summary:

        rank_text = (
            "Dense" if result["rank"] is None
            else f"{result['rank']:.2f}"
        )

        print(
            f"{result['model']:5s} | "
            f"Rank: {rank_text:5s} | "
            f"Parameters: {result['trainable_parameters']:>8,} | "
            f"Relative L2: "
            f"{result['test_relative_l2_mean']:.6f} "
            f"+/- {result['test_relative_l2_std']:.6f} | "
            f"Compression: "
            f"{result['parameter_reduction_percent']:.2f}%"
        )

    print("\nAll consolidation checks passed.")
    print("Exactly 15 experiments included.")
    print("Legacy evaluations excluded.")
    print(f"Output directory: {experiments_dir}")


if __name__ == "__main__":
    main()
