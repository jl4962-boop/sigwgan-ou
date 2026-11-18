"""Empirical statistics of path batches, for comparing against OU theory.

All functions accept tensors of shape ``(N, L, 1)`` (the project format) or
``(N, L)`` and work on any device. Statistics are taken across paths at each
time point, so they also apply to generated (non-OU) samples in later parts.
"""

from __future__ import annotations

import torch


def as_2d(paths: torch.Tensor) -> torch.Tensor:
    if paths.dim() == 3:
        if paths.shape[-1] != 1:
            raise ValueError(f"expected 1 channel, got shape {tuple(paths.shape)}")
        return paths[..., 0]
    if paths.dim() == 2:
        return paths
    raise ValueError(f"expected shape (N, L, 1) or (N, L), got {tuple(paths.shape)}")


def marginal_mean(paths: torch.Tensor) -> torch.Tensor:
    """Mean across paths at each time point. Shape ``(L,)``."""
    return as_2d(paths).double().mean(dim=0)


def marginal_variance(paths: torch.Tensor, unbiased: bool = True) -> torch.Tensor:
    """Variance across paths at each time point. Shape ``(L,)``."""
    return as_2d(paths).double().var(dim=0, unbiased=unbiased)


def empirical_acf(paths: torch.Tensor, max_lag: int | None = None) -> torch.Tensor:
    """Autocorrelation by step lag, averaged over time.

    Each time column is standardised across paths (its own mean and std), then
    ``acf[k] = mean over paths and t of z_t * z_{t+k}``, for k = 0..max_lag.
    For a stationary process this estimates rho(k * dt); ``acf[0]`` is ~1.
    Shape ``(max_lag + 1,)``; default ``max_lag = L - 1``.
    """
    x = as_2d(paths).double()
    n, L = x.shape
    if max_lag is None:
        max_lag = L - 1
    if not 0 <= max_lag <= L - 1:
        raise ValueError(f"max_lag must be in [0, {L - 1}], got {max_lag}")
    z = (x - x.mean(dim=0)) / x.std(dim=0, unbiased=False)
    out = torch.empty(max_lag + 1, dtype=torch.float64, device=x.device)
    for k in range(max_lag + 1):
        out[k] = (z[:, : L - k] * z[:, k:]).mean()
    return out


def empirical_covariance_matrix(paths: torch.Tensor) -> torch.Tensor:
    """L x L sample covariance across paths (unbiased)."""
    x = as_2d(paths).double()
    xc = x - x.mean(dim=0)
    return xc.T @ xc / (x.shape[0] - 1)
