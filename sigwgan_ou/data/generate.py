"""Dataset generation for Part 1: fixed sizes, seeds and grid."""

from __future__ import annotations

from pathlib import Path

import torch

from .io import DEFAULT_ROOT, SPLITS, save_meta, save_split, tensor_sha256
from .ou import DEFAULT_DT, DEFAULT_T, OU_CONFIGS, OUParams, make_time_grid, simulate_ou

# Split sizes and seeds. The same seeds are used for every OU config
# (common random numbers), so main/slow differ only through the parameters.
SPLIT_SIZES: dict[str, int] = {"train": 10_000, "val": 2_000, "test": 2_000}
SPLIT_SEEDS: dict[str, int] = {"train": 0, "val": 1, "test": 2}
# Seed for drawing samples from the fitted AR(1) baseline (kept apart from 0/1/2).
BASELINE_SEED: int = 3

FORMAT_VERSION = 1


def generate_split(
    params: OUParams,
    split: str,
    *,
    T: float = DEFAULT_T,
    dt: float = DEFAULT_DT,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """One split with the project's fixed size and seed. Returns (N, L, 1)."""
    return simulate_ou(
        SPLIT_SIZES[split],
        params,
        T=T,
        dt=dt,
        x0="stationary",
        seed=SPLIT_SEEDS[split],
        device=device,
        dtype=dtype,
    )


def generate_ou_dataset(
    config: str,
    root: str | Path = DEFAULT_ROOT,
    *,
    device: torch.device | str = "cpu",
    T: float = DEFAULT_T,
    dt: float = DEFAULT_DT,
) -> dict:
    """Generate and save train/val/test (+ meta.json) for ``OU_CONFIGS[config]``.

    Returns the metadata dict that was written.
    """
    params = OU_CONFIGS[config]
    grid = make_time_grid(T, dt)
    splits_meta = {}
    for split in SPLITS:
        x = generate_split(params, split, T=T, dt=dt, device=device)
        path = save_split(x, config, split, root)
        splits_meta[split] = {
            "file": path.name,
            "shape": list(x.shape),
            "seed": SPLIT_SEEDS[split],
            "sha256": tensor_sha256(x),
        }
    meta = {
        "format_version": FORMAT_VERSION,
        "config": config,
        "process": "Ornstein-Uhlenbeck: dX = theta (mu - X) dt + sigma dW",
        "params": params.to_dict(),
        "stationary_var": params.stationary_var,
        "grid": {"T": T, "dt": dt, "length": int(grid.numel()), "times": "t_k = k * dt"},
        "x0": "stationary: N(mu, sigma^2 / (2 theta))",
        "simulation": "exact Gaussian transition, float64 internally, stored as float32",
        "dtype": "float32",
        "layout": "(N, L, 1) values only, no time channel",
        "device_used": str(torch.device(device)),
        "torch_version": torch.__version__,
        "splits": splits_meta,
    }
    save_meta(meta, config, root)
    return meta
