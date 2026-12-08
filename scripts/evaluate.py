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

from src.data.splits import load_split
from src.models.build_model import build_model
from scripts.train import add_coordinates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=["fno", "tfno"], required=True)
    parser.add_argument("--rank", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timing-repeats", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    arr = np.load(args.data)
    x = torch.from_numpy(arr["x"].astype(np.float32, copy=False))
    y = torch.from_numpy(arr["y"].astype(np.float32, copy=False)).permute(0, 3, 1, 2).contiguous()

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    rank = float(checkpoint.get("rank", args.rank))
    split_path = args.split or checkpoint.get("split_path")
    if not split_path:
        raise ValueError("No split path was found in the checkpoint or command line.")
    split = load_split(split_path)
    test_indices = split["test"]

    model = build_model(args.model, x.shape[1], rank).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    relative_errors = []
    squared_errors = []
    peak_gpu_bytes = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for start in range(0, len(test_indices), args.batch_size):
            batch_indices = test_indices[start:start + args.batch_size]
            xb = add_coordinates(x[batch_indices].to(device))
            yb = y[batch_indices].to(device)
            pred = model(xb)
            if pred.shape != yb.shape:
                raise RuntimeError(f"Shape mismatch: prediction {pred.shape}, target {yb.shape}")
            flat_error = (pred - yb).reshape(pred.shape[0], -1)
            flat_target = yb.reshape(yb.shape[0], -1)
            numerator = torch.linalg.vector_norm(flat_error, dim=1)
            denominator = torch.linalg.vector_norm(flat_target, dim=1).clamp_min(1e-12)
            relative_errors.extend((numerator / denominator).cpu().numpy().tolist())
            squared_errors.extend(((pred - yb) ** 2).mean(dim=(1, 2, 3)).cpu().numpy().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_gpu_bytes = torch.cuda.max_memory_allocated(device)

    x_test = x[test_indices[:args.batch_size]].to(device)
    xb_test = add_coordinates(x_test)
    with torch.no_grad():
        for _ in range(args.warmup):
            model(xb_test)
        if device.type == "cuda":
            torch.cuda.synchronize()

    per_sample_times = []
    for _ in range(args.timing_repeats):
        started = time.perf_counter()
        with torch.no_grad():
            model(xb_test)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        per_sample_times.append(elapsed / len(xb_test))

    mean_rel_l2 = float(np.mean(relative_errors))
    std_rel_l2 = float(np.std(relative_errors, ddof=1)) if len(relative_errors) > 1 else 0.0
    mean_mse = float(np.mean(squared_errors))
    std_mse = float(np.std(squared_errors, ddof=1)) if len(squared_errors) > 1 else 0.0
    mean_inference = float(np.mean(per_sample_times))
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    checkpoint_path = Path(args.checkpoint)

    metrics = {
        "model": args.model,
        "rank": None if args.model == "fno" else rank,
        "seed": args.seed,
        "test_samples": len(test_indices),
        "test_relative_l2_mean": mean_rel_l2,
        "test_relative_l2_std": std_rel_l2,
        "test_mse_mean": mean_mse,
        "test_mse_std": std_mse,
        "trainable_parameters": params,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "inference_seconds_per_sample": mean_inference,
        "inference_warmup_iterations": args.warmup,
        "inference_timing_repetitions": args.timing_repeats,
        "inference_batch_size": len(xb_test),
        "peak_gpu_bytes": peak_gpu_bytes,
        "device": str(device),
        "split_path": str(split_path),
    }

    parent = checkpoint_path.parent
    (parent / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Evaluation results")
    print("------------------")
    print(f"Model: {args.model.upper()}")
    print(f"Test relative L2: {mean_rel_l2:.6f} +/- {std_rel_l2:.6f}")
    print(f"Test MSE: {mean_mse:.10g} +/- {std_mse:.10g}")
    print(f"Trainable parameters: {params:,}")
    print(f"Checkpoint size: {checkpoint_path.stat().st_size:,} bytes")
    print(f"Mean inference time per sample: {mean_inference:.6f} seconds")
    if peak_gpu_bytes is not None:
        print(f"Peak GPU memory: {peak_gpu_bytes:,} bytes")
    print(f"Results: {parent / 'evaluation.json'}")


if __name__ == "__main__":
    main()
