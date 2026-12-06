
from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from src.models.build_model import build_model
from src.evaluation.metrics import relative_l2



def add_coordinates(x: torch.Tensor) -> torch.Tensor:
    """
    Input:  (B, H, W, 1)
    Output: (B, 3, H, W)

    Coordinates correspond to the interior points
    of the unit square.
    """
    b, h, w, _ = x.shape

    gx = torch.linspace(
        1.0 / (h + 1),
        h / (h + 1),
        h,
        device=x.device
    ).view(1, h, 1, 1).expand(b, h, w, 1)

    gy = torch.linspace(
        1.0 / (w + 1),
        w / (w + 1),
        w,
        device=x.device
    ).view(1, 1, w, 1).expand(b, h, w, 1)

    x = torch.cat([x, gx, gy], dim=-1)

    return x.permute(0, 3, 1, 2).contiguous()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--checkpoint",
        required=True
    )
    parser.add_argument(
        "--model",
        choices=["fno", "tfno"],
        required=True
    )
    parser.add_argument(
        "--rank",
        type=float,
        default=0.05
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    # Load dataset
    arr = np.load(args.data)

    x = torch.tensor(
        arr["x"],
        dtype=torch.float32
    )

    y = torch.tensor(
        arr["y"],
        dtype=torch.float32
    )

    # Convert target to channels-first
    y = y.permute(0, 3, 1, 2).contiguous()

    # Use the same split and seed as training
    dataset_size = len(x)

    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(
        dataset_size,
        generator=generator
    )

    n_train = int(0.8 * dataset_size)
    val_indices = indices[n_train:]

    x_test = x[val_indices]
    y_test = y[val_indices]

    # Build model
    model = build_model(
        args.model,
        x.shape[1],
        args.rank
    ).to(device)

    # Load checkpoint
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state"])

    model.eval()

    # Evaluate
    batch_size = 8
    total_loss = 0.0
    total_samples = 0
    inference_times = []

    print("Device:", device)
    print("Evaluation samples:", len(x_test))

    with torch.no_grad():

        for start in range(0, len(x_test), batch_size):

            xb = x_test[start:start + batch_size].to(device)
            yb = y_test[start:start + batch_size].to(device)

            xb = add_coordinates(xb)

            start_time = time.perf_counter()

            pred = model(xb)

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time

            inference_times.append(elapsed / xb.shape[0])

            loss = relative_l2(pred, yb)

            batch_count = xb.shape[0]

            total_loss += loss.item() * batch_count
            total_samples += batch_count

    mean_loss = total_loss / total_samples
    mean_inference = np.mean(inference_times)

    print("\nEvaluation results")
    print("------------------")
    print(f"Model: {args.model.upper()}")
    print(f"Relative L2 error: {mean_loss:.6f}")
    print(f"Mean inference time per sample: {mean_inference:.6f} seconds")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


if __name__ == "__main__":
    main()
