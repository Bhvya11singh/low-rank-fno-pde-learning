
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.splits import load_split
from src.models.build_model import build_model
from scripts.train import add_coordinates


RUNS = [
    "fno_dense_seed42",
    "fno_dense_seed123",
    "fno_dense_seed2026",
    "tfno_rank001_seed42",
    "tfno_rank001_seed123",
    "tfno_rank001_seed2026",
    "tfno_rank005_seed42",
    "tfno_rank005_seed123",
    "tfno_rank005_seed2026",
    "tfno_rank010_seed42",
    "tfno_rank010_seed123",
    "tfno_rank010_seed2026",
    "tfno_rank020_seed42",
    "tfno_rank020_seed123",
    "tfno_rank020_seed2026",
]


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def load_individual_results(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_figure(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path.name}")


def generate_summary_figures(summary, individual, figures: Path):

    labels = [
        "FNO" if row["model"] == "FNO"
        else f"TFNO {row['rank']:.2f}"
        for row in summary
    ]

    rel_mean = [
        row["test_relative_l2_mean"] for row in summary
    ]

    rel_std = [
        row["test_relative_l2_std"] for row in summary
    ]

    params = [
        row["trainable_parameters"] for row in summary
    ]

    infer = [
        row["inference_seconds_per_sample_mean"] for row in summary
    ]

    infer_std = [
        row["inference_seconds_per_sample_std"] for row in summary
    ]

    train_time = [
        row["training_seconds_mean"] for row in summary
    ]

    train_std = [
        row["training_seconds_std"] for row in summary
    ]

    colors = ["#4C78A8"] + ["#F58518"] * 4

    # 1. Test relative L2 comparison
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        labels,
        rel_mean,
        yerr=rel_std,
        capsize=5,
        color=colors,
    )

    ax.set_ylabel("Test relative L2 error")
    ax.set_title("FNO vs TFNO: Test Accuracy")
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        figures / "test_relative_l2_comparison.png",
    )

    # 2. Parameter count comparison
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(labels, params, color=colors)

    ax.set_ylabel("Trainable parameters")
    ax.set_title("Model Parameter Count")
    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(3, 3),
    )
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        figures / "parameter_count_comparison.png",
    )

    # 3. TFNO rank trade-off
    tfno = [
        row for row in summary
        if row["model"] == "TFNO"
    ]

    ranks = [row["rank"] for row in tfno]

    rank_params = [
        row["trainable_parameters"] for row in tfno
    ]

    rank_rel = [
        row["test_relative_l2_mean"] for row in tfno
    ]

    rank_rel_std = [
        row["test_relative_l2_std"] for row in tfno
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    ax1.plot(
        ranks,
        rank_params,
        marker="o",
        linewidth=2,
    )

    ax1.set_xlabel("Tucker rank")
    ax1.set_ylabel("Trainable parameters")
    ax1.set_title("Rank vs Parameter Count")
    ax1.grid(alpha=0.25)

    ax2.errorbar(
        ranks,
        rank_rel,
        yerr=rank_rel_std,
        marker="o",
        capsize=5,
        linewidth=2,
    )

    ax2.set_xlabel("Tucker rank")
    ax2.set_ylabel("Test relative L2 error")
    ax2.set_title("Rank vs Test Error")
    ax2.grid(alpha=0.25)

    save_figure(
        fig,
        figures / "tfno_rank_tradeoff.png",
    )

    # 4. Accuracy versus parameter count
    fig, ax = plt.subplots(figsize=(8, 5))

    for index, row in enumerate(summary):
        ax.errorbar(
            row["trainable_parameters"],
            row["test_relative_l2_mean"],
            yerr=row["test_relative_l2_std"],
            marker="o",
            markersize=8,
            capsize=5,
            linestyle="none",
            label=labels[index],
            color=colors[index],
        )

    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Test relative L2 error")
    ax.set_title("Accuracy-Compression Trade-off")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        figures / "accuracy_vs_parameters.png",
    )

    # 5. Individual seed results
    fig, ax = plt.subplots(figsize=(9, 5))

    for index, label in enumerate(labels):

        if index == 0:
            matching = [
                row for row in individual
                if row["model"].lower() == "fno"
            ]
        else:
            rank = float(summary[index]["rank"])

            matching = [
                row for row in individual
                if (
                    row["model"].lower() == "tfno"
                    and abs(float(row["rank"]) - rank) < 1e-9
                )
            ]

        matching.sort(
            key=lambda row: int(row["seed"])
        )

        values = [
            float(row["test_relative_l2"])
            for row in matching
        ]

        offsets = np.linspace(
            -0.08,
            0.08,
            len(values),
        )

        ax.scatter(
            np.full(len(values), index) + offsets,
            values,
            s=55,
            color=colors[index],
        )

        ax.plot(
            [index - 0.2, index + 0.2],
            [rel_mean[index], rel_mean[index]],
            linewidth=2,
            color="black",
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Test relative L2 error")
    ax.set_title("Test Results Across Individual Seeds")
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        figures / "individual_seed_results.png",
    )

    # 6. Inference time comparison
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        labels,
        infer,
        yerr=infer_std,
        marker="o",
        capsize=5,
        linewidth=2,
    )

    ax.set_ylabel("Inference seconds per sample")
    ax.set_title("Measured Inference Latency")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        figures / "inference_time_comparison.png",
    )

    # 7. Training time comparison
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        labels,
        train_time,
        yerr=train_std,
        marker="o",
        capsize=5,
        linewidth=2,
    )

    ax.set_ylabel("Training seconds")
    ax.set_title("Measured 30-Epoch Training Time")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        figures / "training_time_comparison.png",
    )


def generate_validation_curves(root: Path, figures: Path):

    selected_runs = [
        "fno_dense_seed42",
        "tfno_rank001_seed42",
        "tfno_rank005_seed42",
        "tfno_rank010_seed42",
        "tfno_rank020_seed42",
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    for run_name in selected_runs:

        history_path = (
            root / "runs" / run_name / "history.json"
        )

        history = load_json(history_path)

        epochs = [
            row["epoch"] for row in history
        ]

        values = [
            row["val_relative_l2"] for row in history
        ]

        if run_name.startswith("fno"):
            label = "FNO"
        else:
            rank_label = run_name.split("_")[1][-3:]
            label = f"TFNO {int(rank_label) / 100:.2f}"

        ax.plot(
            epochs,
            values,
            label=label,
            linewidth=2,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation relative L2 error")
    ax.set_title("Validation Curves (Seed 42)")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        figures / "validation_curves_seed42.png",
    )


def generate_prediction_comparison(root: Path, figures: Path):

    # Load the seed-42 independent test split
    split = load_split(
        root / "data" / "splits" / "darcy32_seed42.npz"
    )

    data = np.load(
        root / "data" / "processed" / "darcy32.npz"
    )

    x = torch.from_numpy(
        data["x"].astype(np.float32, copy=False)
    )

    y = torch.from_numpy(
        data["y"].astype(np.float32, copy=False)
    ).permute(0, 3, 1, 2).contiguous()

    sample_index = int(split["test"][0])

    xb = add_coordinates(
        x[sample_index:sample_index + 1]
    ).cpu()

    target = y[sample_index, 0].numpy()

    permeability = x[
        sample_index, :, :, 0
    ].numpy()

    # Compare dense FNO and two compressed configurations
    model_configs = [
        (
            "fno_dense_seed42",
            "fno",
            None,
            "FNO",
        ),
        (
            "tfno_rank010_seed42",
            "tfno",
            0.10,
            "TFNO rank 0.10",
        ),
        (
            "tfno_rank020_seed42",
            "tfno",
            0.20,
            "TFNO rank 0.20",
        ),
    ]

    predictions = []

    for run_name, model_name, rank, label in model_configs:

        checkpoint_path = (
            root / "runs" / run_name / "best.pt"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}"
            )

        model = build_model(
            model_name,
            32,
            rank if rank is not None else 0.05,
        ).cpu()

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        model.eval()

        with torch.no_grad():
            prediction = model(xb)[0, 0].numpy()

        predictions.append(
            (label, prediction)
        )

    common_min = min(
        target.min(),
        *(
            prediction.min()
            for _, prediction in predictions
        ),
    )

    common_max = max(
        target.max(),
        *(
            prediction.max()
            for _, prediction in predictions
        ),
    )

    error_max = max(
        np.abs(target - prediction).max()
        for _, prediction in predictions
    )

    # IMPORTANT: Five columns are needed:
    # 0 = Permeability
    # 1 = True pressure
    # 2 = FNO
    # 3 = TFNO rank 0.10
    # 4 = TFNO rank 0.20
    fig, axes = plt.subplots(
        2,
        5,
        figsize=(20, 8),
    )

    plot_items = [
        (
            axes[0, 0],
            permeability,
            "Permeability",
            "viridis",
            None,
            None,
        ),
        (
            axes[0, 1],
            target,
            "True Pressure",
            "viridis",
            common_min,
            common_max,
        ),
    ]

    for index, (label, prediction) in enumerate(predictions):

        column = index + 2

        plot_items.append(
            (
                axes[0, column],
                prediction,
                f"{label} Prediction",
                "viridis",
                common_min,
                common_max,
            )
        )

        plot_items.append(
            (
                axes[1, column],
                np.abs(target - prediction),
                f"{label} Absolute Error",
                "magma",
                0,
                error_max,
            )
        )

    # First two cells in the lower row are intentionally blank.
    axes[1, 0].axis("off")
    axes[1, 1].axis("off")

    for ax, field, title, cmap, low, high in plot_items:

        image = ax.imshow(
            field,
            origin="lower",
            cmap=cmap,
            vmin=low,
            vmax=high,
        )

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

    fig.suptitle(
        f"Independent Test Sample {sample_index}",
        fontsize=14,
    )

    save_figure(
        fig,
        figures / "prediction_comparison_seed42.png",
    )


def main():

    root = PROJECT_ROOT

    figures = root / "figures"
    figures.mkdir(exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "figure.dpi": 150,
    })

    summary = load_json(
        root / "experiments" / "summary.json"
    )

    individual = load_individual_results(
        root / "experiments" / "all_results.csv"
    )

    if len(summary) != 5:
        raise RuntimeError(
            f"Expected 5 model configurations, found {len(summary)}."
        )

    if len(individual) != 15:
        raise RuntimeError(
            f"Expected 15 experiment results, found {len(individual)}."
        )

    actual_runs = {
        row["experiment"] for row in individual
    }

    if actual_runs != set(RUNS):
        raise RuntimeError(
            "The individual results do not contain exactly "
            "the expected 15 experiments."
        )

    print("Generating summary figures...")

    generate_summary_figures(
        summary,
        individual,
        figures,
    )

    print("\nGenerating validation curves...")

    generate_validation_curves(
        root,
        figures,
    )

    print("\nGenerating prediction comparison...")

    generate_prediction_comparison(
        root,
        figures,
    )

    print("\nAll figures generated successfully.")
    print(f"Output directory: {figures}")


if __name__ == "__main__":
    main()
