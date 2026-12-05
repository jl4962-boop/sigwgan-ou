"""Test metrics in original units, with an explicitly fixed depth-five signature map.

No trainable component or checkpoint selection takes place here. Signature means
are accumulated in float64 in bounded-memory chunks. Raw full-path Sig-W1 and
k!-weighted dyadic Sig-W1 are separate metrics; neither replaces marginal or
correlation checks.
"""
from __future__ import annotations

import math
import statistics
import torch

from ..baselines.ar1 import fit_ar1
from ..data.ou import OUParams, ou_autocorrelation, ou_variance
from ..data.stats import as_2d, empirical_acf, marginal_mean, marginal_variance
from ..signatures import augment_paths
from ..training.metrics import marginal_w1, correlation_mae, covariance_mae
from ..training.objective import dyadic_windows, fast_signature, level_weights


@torch.no_grad()
def signature_means(paths: torch.Tensor, *, depth: int = 5, dyadic_levels: int = 3,
                    chunk_size: int = 256) -> torch.Tensor:
    """One expected-signature estimate per window (time + initial zero basepoint).

    Matches Part 3's windows and augmentation: time re-scaled to [0,1] in each
    window; basepoint only for windows that start at the original t=0. Values
    remain in original units. Never average chunk norms: first average features.
    """
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    x = as_2d(paths).double().unsqueeze(-1)
    if x.shape[0] < 2 or not torch.isfinite(x).all():
        raise ValueError('need at least two finite paths')
    means = []
    for start, stop in dyadic_windows(x.shape[1], dyadic_levels):
        total = None
        for chunk in x.split(chunk_size):
            f = fast_signature(augment_paths(chunk[:, start:stop], basepoint=(start == 0)), depth)
            v = f.sum(0)
            total = v if total is None else total + v
        means.append(total / x.shape[0])
    return torch.stack(means)


class TestReference:
    """Fixed real test reference, not a validation monitor or a training target."""
    __test__ = False

    def __init__(self, test: torch.Tensor, params: OUParams, *, dt: float,
                 depth: int = 5, dyadic_levels: int = 3, chunk_size: int = 256):
        if depth != 5 or dyadic_levels != 3:
            raise ValueError('the common test metrics require depth=5 and dyadic_levels=3')
        self.test = as_2d(test).double().unsqueeze(-1)
        if self.test.shape[0] < 2 or not torch.isfinite(self.test).all():
            raise ValueError('test reference needs at least two finite paths')
        self.params, self.dt = params, dt
        self.depth, self.dyadic_levels, self.chunk_size = depth, dyadic_levels, chunk_size
        self.target = signature_means(self.test, depth=depth, dyadic_levels=dyadic_levels,
                                      chunk_size=chunk_size)
        self.weights = level_weights(2, depth, True, dtype=torch.float64)

    @torch.no_grad()
    def measure(self, paths: torch.Tensor) -> dict:
        x = as_2d(paths).double()
        if x.shape[1] != self.test.shape[1] or x.shape[0] < 2 or not torch.isfinite(x).all():
            raise ValueError('paths must be finite, have >=2 samples and match the test grid')
        if (marginal_variance(x) <= 0).any():
            raise ValueError('correlations are undefined for a constant marginal')
        means = signature_means(x, depth=self.depth, dyadic_levels=self.dyadic_levels,
                                chunk_size=self.chunk_size)
        gap = means - self.target
        times = torch.arange(x.shape[1], dtype=torch.float64) * self.dt
        v, m, acf = marginal_variance(x), marginal_mean(x), empirical_acf(x)
        z = x[:, -1] - x[:, -1].mean()
        second = z.square().mean()
        out = {
            'marginal_w1': marginal_w1(x, self.test).mean().item(),
            'corr_mae': correlation_mae(x, self.test).item(),
            'cov_mae': covariance_mae(x, self.test).item(),
            'sigw1_d5_raw_full': gap[0].norm().item(),
            'sigw1_d5_factorial_dyadic3': (gap * self.weights).norm(dim=1).sum().item(),
            'mean_rmse_theory': ((m - self.params.mu).square().mean().sqrt()).item(),
            'variance_rmse_theory': ((v - ou_variance(times, self.params)).square().mean().sqrt()).item(),
            'acf_rmse_theory': ((acf - ou_autocorrelation(times, self.params)).square().mean().sqrt()).item(),
            'mean': x.mean().item(), 'var_t0': v[0].item(), 'var_avg': v.mean().item(),
            'acf_lag1': acf[1].item(), 'acf_lag10': acf[min(10, len(acf)-1)].item(),
            'skew_t1': (z.pow(3).mean() / second.pow(1.5)).item(),
            'excess_kurtosis_t1': (z.pow(4).mean() / second.square() - 3).item(),
        }
        try:
            f = fit_ar1(x, self.dt)
            out.update(ar1_theta=f.theta, ar1_mu=f.mu, ar1_sigma=f.sigma)
            out['ar1_fit_valid'] = True
        except ValueError:
            # JSON null rather than non-standard NaN; this is a diagnostic failure.
            out.update(ar1_theta=None, ar1_mu=None, ar1_sigma=None, ar1_fit_valid=False)
        return out


DISTANCES = ('marginal_w1', 'corr_mae', 'cov_mae', 'sigw1_d5_raw_full',
             'sigw1_d5_factorial_dyadic3')


def add_floor_ratios(metrics: dict, floors: dict) -> dict:
    """A zero real-real denominator produces null, never a misleading finite ratio."""
    out = dict(metrics)
    for key in DISTANCES:
        floor = floors[key]
        out[key + '_ratio'] = metrics[key] / floor if floor > 0 else None
    return out


def numeric_summary(rows: list[dict]) -> dict:
    """Descriptive mean/SD/min/max; not confidence intervals."""
    out = {}
    keys = set.intersection(*(set(r) for r in rows)) if rows else set()
    for key in sorted(keys):
        values = [r[key] for r in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in values):
            out[key] = {'n': len(values), 'mean': statistics.mean(values),
                        'std': statistics.stdev(values) if len(values) > 1 else 0.0,
                        'min': min(values), 'max': max(values)}
    return out
