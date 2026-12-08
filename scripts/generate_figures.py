from __future__ import annotations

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


def fmt(mean: float, std: float) -> str:
    return f"{mean:.4f} +/- {std:.4f}"


def main() -> None:
    root = PROJECT_ROOT
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

    summary_path = root / "experiments" / "summary.json"
    if not summary_path.exists():
        raise RuntimeError("Run consolidate_results.py first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    labels = ["FNO" if row["model"] == "FNO" else f"TFNO {row['rank']:.2f}" for row in summary]
    rel_mean = [row["test_relative_l2_mean"] for row in summary]
    rel_std = [row["test_relative_l2_std"] for row in summary]
    params = [row["trainable_parameters"] for row in summary]
    infer = [row["inference_seconds_per_sample_mean"] for row in summary]
    infer_std = [row["inference_seconds_per_sample_std"] for row in summary]
    train_time = [row["training_seconds_mean"] or 0 for row in summary]
    train_std = [row["training_seconds_std"] or 0 for row in summary]
    checkpoint = [row["checkpoint_bytes_mean"] for row in summary]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, rel_mean, yerr=rel_std, capsize=5, color=["#4C78A8"] + ["#F58518"] * 4)
    ax.set_ylabel("Test relative L2")
    ax.set_title("FNO vs TFNO test accuracy")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "test_relative_l2_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, params, color=["#4C78A8"] + ["#F58518"] * 4)
    ax.set_ylabel("Trainable parameters")
    ax.set_title("Parameter count")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(3, 3))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "parameter_count_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    tfno = [row for row in summary if row["model"] == "TFNO"]
    ranks = [row["rank"] for row in tfno]
    rank_params = [row["trainable_parameters"] for row in tfno]
    rank_rel = [row["test_relative_l2_mean"] for row in tfno]
    rank_rel_std = [row["test_relative_l2_std"] for row in tfno]
    rank_infer = [row["inference_seconds_per_sample_mean"] for row in tfno]
    rank_infer_std = [row["inference_seconds_per_sample_std"] for row in tfno]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(ranks, rank_params, marker="o", linewidth=2)
    ax1.set_xlabel("TFNO rank")
    ax1.set_ylabel("Trainable parameters")
    ax1.set_title("Rank vs parameters")
    ax1.grid(alpha=0.25)
    ax2.errorbar(ranks, rank_rel, yerr=rank_rel_std, marker="o", capsize=5, linewidth=2)
    ax2.set_xlabel("TFNO rank")
    ax2.set_ylabel("Test relative L2")
    ax2.set_title("Rank vs test error")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "tfno_rank_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(labels, infer, yerr=infer_std, marker="o", capsize=5, linewidth=2)
    ax.set_ylabel("Inference seconds per sample")
    ax.set_title("Measured inference latency")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "inference_time_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(labels, train_time, yerr=train_std, marker="o", capsize=5, linewidth=2)
    ax.set_ylabel("Full training seconds")
    ax.set_title("Measured 30-epoch training time")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "training_time_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Training and validation curves for seed 42 if available.
    curves = []
    for run_dir in sorted((root / "runs").glob("*seed42")):
        history_path = run_dir / "history.json"
        if history_path.exists():
            curves.append((run_dir.name, json.loads(history_path.read_text(encoding="utf-8"))))
    if curves:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, history in curves:
            epochs = [row["epoch"] for row in history]
            ax.plot(epochs, [row["val_relative_l2"] for row in history], label=name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation relative L2")
        ax.set_title("Validation curves (seed 42)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "validation_curves_seed42.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Prediction comparison using seed 42 FNO and rank 0.05 TFNO.
    seed42_split = load_split(root / "data" / "splits" / "darcy32_seed42.npz")
    arr = np.load(root / "data" / "processed" / "darcy32.npz")
    x = torch.from_numpy(arr["x"].astype(np.float32, copy=False))
    y = torch.from_numpy(arr["y"].astype(np.float32, copy=False)).permute(0, 3, 1, 2).contiguous()
    sample_index = int(seed42_split["test"][0])
    xb = add_coordinates(x[sample_index:sample_index + 1]).cpu()
    target = y[sample_index, 0].numpy()
    permeability = x[sample_index, :, :, 0].numpy()

    models = []
    for run_dir, rank in ((root / "runs" / "fno_dense_seed42", None), (root / "runs" / "tfno_rank005_seed42", 0.05)):
        checkpoint_path = run_dir / "best.pt"
        if not checkpoint_path.exists():
            continue
        model_name = "fno" if rank is None else "tfno"
        model = build_model(model_name, 32, rank or 0.05).cpu()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        with torch.no_grad():
            prediction = model(xb)[0, 0].numpy()
        models.append((model_name, prediction))

    if models:
        vmin = min(target.min(), *(prediction.min() for _, prediction in models))
        vmax = max(target.max(), *(prediction.max() for _, prediction in models))
        error_max = max(np.abs(target - prediction).max() for _, prediction in models)
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        plot_items = [
            (axes[0, 0], permeability, "Permeability", "viridis", None, None),
            (axes[0, 1], target, "True pressure", "viridis", vmin, vmax),
        ]
        if len(models) >= 1:
            plot_items.append((axes[0, 2], models[0][1], "FNO prediction", "viridis", vmin, vmax))
        tfno_model = next(((name, pred) for name, pred in models if name == "tfno"), None)
        if tfno_model:
            plot_items.append((axes[1, 1], tfno_model[1], "TFNO 0.05 prediction", "viridis", vmin, vmax))
            plot_items.append((axes[1, 2], np.abs(target - tfno_model[1]), "TFNO absolute error", "magma", 0, error_max))
        fno_model = next(((name, pred) for name, pred in models if name == "fno"), None)
        if fno_model:
            plot_items.append((axes[1, 0], np.abs(target - fno_model[1]), "FNO absolute error", "magma", 0, error_max))
        for ax, field, title, cmap, low, high in plot_items:
            image = ax.imshow(field, origin="lower", cmap=cmap, vmin=low, vmax=high)
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"Independent-test sample {sample_index}")
        fig.tight_layout()
        fig.savefig(figures / "prediction_comparison_seed42.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"Generated figures in {figures}")


if __name__ == "__main__":
    main()
