
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.models.build_model import build_model


def add_coordinates(x):
    b, h, w, _ = x.shape

    gx = torch.linspace(0, 1, h, device=x.device)
    gy = torch.linspace(0, 1, w, device=x.device)

    gx = gx.view(1, h, 1, 1).expand(b, h, w, 1)
    gy = gy.view(1, 1, w, 1).expand(b, h, w, 1)

    x = torch.cat([x, gx, gy], dim=-1)

    return x.permute(0, 3, 1, 2).contiguous()


def load_model(name, checkpoint_path, grid_size, device):
    model = build_model(name, grid_size, rank=0.05).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model


def main():

    device = torch.device("cpu")

    data = np.load("data/processed/darcy32.npz")

    x = torch.tensor(data["x"], dtype=torch.float32)
    y = torch.tensor(data["y"], dtype=torch.float32)

    # Reproduce the same 80/20 split used during training
    generator = torch.Generator().manual_seed(42)

    permutation = torch.randperm(
        len(x),
        generator=generator
    )

    n_train = int(0.8 * len(x))
    val_indices = permutation[n_train:]

    # Select one validation sample
    sample_index = val_indices[0].item()

    input_sample = x[sample_index:sample_index + 1]
    target = y[sample_index, :, :, 0].numpy()

    model_input = add_coordinates(input_sample).to(device)

    fno = load_model(
        "fno",
        "runs/fno/best.pt",
        x.shape[1],
        device
    )

    tfno = load_model(
        "tfno",
        "runs/tfno/best.pt",
        x.shape[1],
        device
    )

    with torch.no_grad():
        fno_prediction = fno(model_input)
        tfno_prediction = tfno(model_input)

    fno_prediction = fno_prediction[0, 0].numpy()
    tfno_prediction = tfno_prediction[0, 0].numpy()

    permeability = x[sample_index, :, :, 0].numpy()

    fno_error = np.abs(target - fno_prediction)
    tfno_error = np.abs(target - tfno_prediction)

    # Use common pressure limits for fair visual comparison
    vmin = min(target.min(), fno_prediction.min(),
               tfno_prediction.min())

    vmax = max(target.max(), fno_prediction.max(),
               tfno_prediction.max())

    error_max = max(fno_error.max(), tfno_error.max())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    plots = [
        (axes[0, 0], permeability, "Input permeability", "viridis", None, None),
        (axes[0, 1], target, "True pressure", "viridis", vmin, vmax),
        (axes[0, 2], fno_prediction, "FNO prediction", "viridis", vmin, vmax),
        (axes[1, 0], fno_error, "FNO absolute error", "magma", 0, error_max),
        (axes[1, 1], tfno_prediction, "TFNO prediction", "viridis", vmin, vmax),
        (axes[1, 2], tfno_error, "TFNO absolute error", "magma", 0, error_max),
    ]

    for ax, field, title, cmap, low, high in plots:
        image = ax.imshow(
            field,
            origin="lower",
            cmap=cmap,
            vmin=low,
            vmax=high
        )

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"FNO vs TFNO Darcy Flow Comparison | Validation sample {sample_index}",
        fontsize=14
    )

    plt.tight_layout()

    output_dir = Path("figures")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "fno_tfno_comparison.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Comparison figure saved to:", output_path)

    print("\nSample-wise relative L2 errors:")
    print(
        "FNO:",
        np.linalg.norm(fno_prediction - target)
        / (np.linalg.norm(target) + 1e-12)
    )

    print(
        "TFNO:",
        np.linalg.norm(tfno_prediction - target)
        / (np.linalg.norm(target) + 1e-12)
    )


if __name__ == "__main__":
    main()
