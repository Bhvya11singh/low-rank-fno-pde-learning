from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, Subset

from src.data.splits import create_three_way_split, save_split
from src.evaluation.metrics import relative_l2
from src.models.build_model import build_model
from src.utils.seed import set_seed


def add_coordinates(x: torch.Tensor) -> torch.Tensor:
    b, h, w, _ = x.shape
    gx = torch.linspace(
        1.0 / (h + 1),
        h / (h + 1),
        h,
        device=x.device,
        dtype=x.dtype,
    ).view(1, h, 1, 1).expand(b, h, w, 1)
    gy = torch.linspace(
        1.0 / (w + 1),
        w / (w + 1),
        w,
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, w, 1).expand(b, h, w, 1)
    return torch.cat([x, gx, gy], dim=-1).permute(0, 3, 1, 2).contiguous()


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", choices=["fno", "tfno"], default="fno")
    parser.add_argument("--rank", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split-dir", default="data/splits")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    arr = np.load(args.data)
    x = torch.from_numpy(arr["x"].astype(np.float32, copy=False))
    y = torch.from_numpy(arr["y"].astype(np.float32, copy=False)).permute(0, 3, 1, 2).contiguous()

    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("Expected four-dimensional input and target arrays.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("Input and target sample counts differ.")
    if x.shape[1:3] != y.shape[2:4]:
        raise ValueError("Input and target spatial shapes differ.")

    split = create_three_way_split(len(x), args.seed)
    split_name = f"{Path(args.data).stem}_seed{args.seed}.npz"
    split_path = Path(args.split_dir) / split_name
    save_split(split_path, split, args.seed)

    dataset = TensorDataset(x, y)
    train_ds = Subset(dataset, split["train"].tolist())
    val_ds = Subset(dataset, split["val"].tolist())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(args.model, x.shape[1], args.rank).to(device)
    params = count_parameters(model)

    sample_x, sample_y = next(iter(train_loader))
    sample_x = add_coordinates(sample_x.to(device))
    with torch.no_grad():
        sample_pred = model(sample_x)
    if sample_pred.shape != sample_y.shape:
        raise RuntimeError(f"Shape mismatch: prediction {sample_pred.shape}, target {sample_y.shape}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    rank_label = "dense" if args.model == "fno" else f"rank{args.rank:.2f}".replace(".", "")
    outdir = Path("runs") / f"{args.model}_{rank_label}_seed{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    history = []
    best_val = float("inf")
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_values = []
        for xb, yb in train_loader:
            xb = add_coordinates(xb.to(device))
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = relative_l2(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_values.append(loss.item())
        train_loss = float(np.mean(train_values))

        model.eval()
        val_values = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = add_coordinates(xb.to(device))
                yb = yb.to(device)
                pred = model(xb)
                val_values.append(relative_l2(pred, yb).item())
        val_loss = float(np.mean(val_values))
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_relative_l2": train_loss,
            "val_relative_l2": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} | train relL2={train_loss:.6f} | val relL2={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            checkpoint = {
                "model_state": model.state_dict(),
                "model": args.model,
                "rank": args.rank,
                "grid_size": x.shape[1],
                "trainable_parameters": params,
                "seed": args.seed,
                "best_val_loss": best_val,
                "epochs_completed": epoch,
                "split_path": str(split_path),
                "config": vars(args),
            }
            torch.save(checkpoint, outdir / "best.pt")

    elapsed = time.perf_counter() - start
    config = {
        "model": args.model,
        "rank": args.rank,
        "seed": args.seed,
        "grid_size": x.shape[1],
        "n_modes": [8, 8],
        "hidden_channels": 32,
        "in_channels": 3,
        "out_channels": 1,
        "n_layers": 4,
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "CosineAnnealingLR",
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "train_samples": len(split["train"]),
        "val_samples": len(split["val"]),
        "test_samples": len(split["test"]),
        "split_path": str(split_path),
        "trainable_parameters": params,
        "training_seconds": elapsed,
    }
    (outdir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (outdir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Best validation relative L2: {best_val:.6f}")
    print(f"Trainable parameters: {params:,}")
    print(f"Experiment directory: {outdir}")
    print(f"Split file: {split_path}")


if __name__ == "__main__":
    main()
