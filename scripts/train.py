
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.models.build_model import build_model
from src.evaluation.metrics import relative_l2
from src.utils.seed import set_seed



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
    parser.add_argument("--model", choices=["fno", "tfno"], default="fno")
    parser.add_argument("--rank", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    # Load dataset
    arr = np.load(args.data)

    x = torch.tensor(arr["x"], dtype=torch.float32)
    y = torch.tensor(arr["y"], dtype=torch.float32)
    # Convert target from (N, H, W, 1) to (N, 1, H, W)
    y = y.permute(0, 3, 1, 2).contiguous()


    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("Expected four-dimensional input and target arrays.")

    print("Original input:", x.shape)
    print("Target:", y.shape)

    dataset = TensorDataset(x, y)

    # 80% training, 20% validation
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train

    train_ds, val_ds = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Build model
    model = build_model(
        args.model,
        x.shape[1],
        args.rank
    ).to(device)

    params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Device: {device}")
    print(f"Trainable parameters: {params:,}")

    # Verify input/output dimensions
    sample_x, sample_y = next(iter(train_loader))

    sample_x = add_coordinates(sample_x.to(device))

    with torch.no_grad():
        sample_pred = model(sample_x)

    print("Model input:", sample_x.shape)
    print("Model output:", sample_pred.shape)
    print("Expected output:", sample_y.shape)

    if sample_pred.shape != sample_y.shape:
        raise RuntimeError(
            f"Shape mismatch: prediction {sample_pred.shape}, "
            f"target {sample_y.shape}"
        )

    print("Forward pass successful!")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # Checkpoint directory
    outdir = Path("runs") / args.model
    outdir.mkdir(parents=True, exist_ok=True)

    best = float("inf")

    start = time.perf_counter()

    print("\nStarting training...\n")

    for epoch in range(1, args.epochs + 1):

        # Training
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:

            xb = add_coordinates(xb.to(device))
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)

            pred = model(xb)

            loss = relative_l2(pred, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            train_loss += loss.item() * xb.shape[0]

        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for xb, yb in val_loader:

                xb = add_coordinates(xb.to(device))
                yb = yb.to(device)

                pred = model(xb)

                loss = relative_l2(pred, yb)

                val_loss += loss.item() * xb.shape[0]

        val_loss /= len(val_ds)

        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train relL2={train_loss:.6f} | "
            f"val relL2={val_loss:.6f}"
        )

        # Save best checkpoint
        if val_loss < best:

            best = val_loss

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model": args.model,
                    "rank": args.rank,
                    "grid_size": x.shape[1],
                    "params": params,
                    "seed": args.seed,
                    "best_val_loss": best,
                },
                outdir / "best.pt"
            )

    elapsed = time.perf_counter() - start

    print("\nTraining completed.")
    print(f"Best validation relative L2: {best:.6f}")
    print(f"Training time: {elapsed:.1f} seconds")
    print(f"Checkpoint: {outdir / 'best.pt'}")


if __name__ == "__main__":
    main()
