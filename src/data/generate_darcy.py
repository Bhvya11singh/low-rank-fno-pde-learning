
"""Generate a synthetic 2D Darcy-flow dataset.

Solves:
    -div(a grad u) = 1

on the unit square with zero Dirichlet boundary conditions.

Uses a finite-volume-style five-point discretization
with harmonic averaging at cell faces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def smooth_permeability(
    n: int,
    rng: np.random.Generator
) -> np.ndarray:

    noise = rng.normal(size=(n, n))
    field = noise.copy()

    # Smooth without wrapping opposite boundaries together.
    for _ in range(8):
        padded = np.pad(field, 1, mode="reflect")

        center = padded[1:-1, 1:-1]
        up = padded[:-2, 1:-1]
        down = padded[2:, 1:-1]
        left = padded[1:-1, :-2]
        right = padded[1:-1, 2:]

        field = (
            4 * center + up + down + left + right
        ) / 8.0

    field = (field - field.mean()) / (field.std() + 1e-8)

    return np.exp(0.7 * field).astype(np.float32)


def harmonic_mean(a, b):
    return 2.0 * a * b / (a + b + 1e-12)


def solve_darcy(a: np.ndarray) -> np.ndarray:

    n = a.shape[0]

    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("Permeability must be a square 2D array.")

    if np.any(a <= 0) or not np.all(np.isfinite(a)):
        raise ValueError("Permeability must be positive and finite.")

    h = 1.0 / (n + 1)
    invh2 = 1.0 / (h * h)

    # Neighbor permeability arrays.
    # At boundaries, extend the nearest interior value.
    a_right = np.empty_like(a)
    a_left = np.empty_like(a)
    a_up = np.empty_like(a)
    a_down = np.empty_like(a)

    a_right[:-1, :] = a[1:, :]
    a_right[-1, :] = a[-1, :]

    a_left[1:, :] = a[:-1, :]
    a_left[0, :] = a[0, :]

    a_up[:, :-1] = a[:, 1:]
    a_up[:, -1] = a[:, -1]

    a_down[:, 1:] = a[:, :-1]
    a_down[:, 0] = a[:, 0]

    # Harmonic face coefficients.
    axp = harmonic_mean(a, a_right)
    axm = harmonic_mean(a, a_left)

    ayp = harmonic_mean(a, a_up)
    aym = harmonic_mean(a, a_down)

    # Construct sparse finite-volume matrix.
    A = lil_matrix((n * n, n * n), dtype=np.float64)

    rhs = np.ones(n * n, dtype=np.float64)

    for i in range(n):
        for j in range(n):

            k = i * n + j

            # Diagonal contribution includes boundary faces.
            diagonal = (
                axp[i, j]
                + axm[i, j]
                + ayp[i, j]
                + aym[i, j]
            ) * invh2

            A[k, k] = diagonal

            # Interior neighbors only.
            if i + 1 < n:
                A[k, (i + 1) * n + j] = -axp[i, j] * invh2

            if i - 1 >= 0:
                A[k, (i - 1) * n + j] = -axm[i, j] * invh2

            if j + 1 < n:
                A[k, i * n + (j + 1)] = -ayp[i, j] * invh2

            if j - 1 >= 0:
                A[k, i * n + (j - 1)] = -aym[i, j] * invh2

    A = A.tocsr()

    # Solve the linear system.
    u = spsolve(A, rhs)

    # Check the numerical linear-system residual.
    residual = np.linalg.norm(A @ u - rhs) / np.linalg.norm(rhs)

    if not np.all(np.isfinite(u)):
        raise RuntimeError("Non-finite pressure solution encountered.")

    if residual > 1e-8:
        raise RuntimeError(
            f"Linear solver residual too large: {residual:.3e}"
        )

    return u.reshape(n, n).astype(np.float32)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--grid", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/darcy32.npz"
    )

    args = parser.parse_args()

    if args.samples < 10 or args.grid < 8:
        raise ValueError("Use at least 10 samples and grid >= 8.")

    rng = np.random.default_rng(args.seed)

    xs = []
    ys = []

    for idx in range(args.samples):

        a = smooth_permeability(args.grid, rng)
        u = solve_darcy(a)

        xs.append(a[..., None])
        ys.append(u[..., None])

        if (idx + 1) % 25 == 0:
            print(f"Generated {idx + 1}/{args.samples}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    x_array = np.stack(xs)
    y_array = np.stack(ys)

    np.savez_compressed(
        out,
        x=x_array,
        y=y_array
    )

    print("\nDataset generated successfully.")
    print("Output:", out)
    print("Input shape:", x_array.shape)
    print("Target shape:", y_array.shape)
    print("Permeability range:", x_array.min(), x_array.max())
    print("Pressure range:", y_array.min(), y_array.max())


if __name__ == "__main__":
    main()
