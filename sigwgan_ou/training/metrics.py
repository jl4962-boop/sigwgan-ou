"""Validation diagnostics used during training for checkpoint selection and tuning.

These are deliberately light-weight and computed on the **validation** split
only; the test split is left untouched for the final evaluation (Part 4).
They implement the two headline metrics of the project proposal and of the
paper's Section 5:

* marginal distribution metric: 1-D Wasserstein-1 distance between the real and
  generated marginals at each time point, averaged over the 51 time points;
* correlation metric: mean absolute difference between the real and generated
  L x L correlation matrices of (X_{t_0}, ..., X_{t_50}) (the paper sums
  |rho - rho_hat| over all (s, t); we average over the off-diagonal pairs so the
  number does not depend on L).

Because both metrics are non-zero even for a perfect generator (finite samples),
:class:`ValidationMonitor` also computes their *noise floor*: the same metric
between the training set (10 000 real paths, the same size as the generated
sample) and the validation set. Ratios metric / floor near 1 mean the generator
is as close to the validation data as an independent real sample of the same
size; this ratio is what the selection score averages.
"""

from __future__ import annotations

import math

import torch

from ..baselines.ar1 import fit_ar1
from ..data.stats import as_2d, empirical_acf, empirical_covariance_matrix, marginal_variance
from ..signatures import SigWassersteinLoss


def marginal_w1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact W1 between the empirical marginals of ``a`` and ``b`` at each time. Shape (L,).

    Uses W1 = integral |F_a(x) - F_b(x)| dx over the merged sample; the two
    samples may have different sizes. Computed in float64.
    """
    a = as_2d(a).double().T.contiguous()  # (L, n_a)
    b = as_2d(b).double().T.contiguous()  # (L, n_b)
    if a.shape[0] != b.shape[0]:
        raise ValueError("a and b must have the same number of time points")
    a_sorted = a.sort(dim=1).values
    b_sorted = b.sort(dim=1).values
    allv = torch.cat((a_sorted, b_sorted), dim=1).sort(dim=1).values
    left = allv[:, :-1].contiguous()
    widths = allv[:, 1:] - allv[:, :-1]
    fa = torch.searchsorted(a_sorted, left, right=True).double() / a.shape[1]
    fb = torch.searchsorted(b_sorted, left, right=True).double() / b.shape[1]
    return ((fa - fb).abs() * widths).sum(dim=1)


def correlation_matrix(paths: torch.Tensor) -> torch.Tensor:
    cov = empirical_covariance_matrix(paths)
    sd = cov.diagonal().clamp_min(1e-300).sqrt()
    return cov / (sd[:, None] * sd[None, :])


def correlation_mae(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean |corr_a(s,t) - corr_b(s,t)| over the off-diagonal pairs s != t."""
    diff = (correlation_matrix(a) - correlation_matrix(b)).abs()
    L = diff.shape[0]
    return (diff.sum() - diff.diagonal().sum()) / (L * (L - 1))


def covariance_mae(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean |cov_a(s,t) - cov_b(s,t)| over all (s, t)."""
    return (empirical_covariance_matrix(a) - empirical_covariance_matrix(b)).abs().mean()


def path_summary(paths: torch.Tensor, dt: float) -> dict:
    """Scalar descriptors of a batch of paths (for logs; no reference needed)."""
    x = as_2d(paths).double()
    acf = empirical_acf(x, max_lag=10)
    out = {
        "mean": x.mean().item(),
        "var_avg": marginal_variance(x).mean().item(),
        "var_t0": x[:, 0].var().item(),
        "acf_lag1": acf[1].item(),
        "acf_lag10": acf[10].item(),
    }
    try:
        fit = fit_ar1(x, dt=dt)
        out.update(ar1_theta=fit.theta, ar1_mu=fit.mu, ar1_sigma=fit.sigma)
    except ValueError:  # slope outside (0, 1): no OU matches the generated paths
        out.update(ar1_theta=float("nan"), ar1_mu=float("nan"), ar1_sigma=float("nan"))
    return out


class ValidationMonitor:
    """Compare generated paths with the validation split; scores relative to noise floors."""

    def __init__(self, train: torch.Tensor, val: torch.Tensor, *, dt: float, sig_depth: int = 3) -> None:
        if train.shape[1:] != val.shape[1:]:
            raise ValueError("train and val must have the same path shape")
        self.val = val
        self.dt = dt
        # Reference Sig-W1: Part 2 default (depth 3, raw), target = validation mean signature,
        # so it is comparable across runs that train with different depths/weights.
        self.sig_val = SigWassersteinLoss(val, depth=sig_depth)
        self.floors = self._raw(train)
        self.val_summary = path_summary(val, dt)

    def to(self, device) -> "ValidationMonitor":
        self.val = self.val.to(device)
        self.sig_val = self.sig_val.to(device)
        return self

    @torch.no_grad()
    def _raw(self, paths: torch.Tensor) -> dict:
        paths = paths.to(self.val.device)
        return {
            "marginal_w1": marginal_w1(paths, self.val).mean().item(),
            "corr_mae": correlation_mae(paths, self.val).item(),
            "cov_mae": covariance_mae(paths, self.val).item(),
            "sigw1_val_d3": self.sig_val(paths.to(self.sig_val.target.dtype)).item(),
        }

    @torch.no_grad()
    def __call__(self, paths: torch.Tensor) -> dict:
        raw = self._raw(paths)
        out = dict(raw)
        for key, floor in self.floors.items():
            out[f"{key}_ratio"] = raw[key] / floor if floor > 0 else math.inf
        # Selection score: average of the two headline metrics, each relative to its floor.
        out["score"] = 0.5 * (out["marginal_w1_ratio"] + out["corr_mae_ratio"])
        out.update(path_summary(paths, self.dt))
        return out
