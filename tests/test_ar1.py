"""Tests for the AR(1) / parametric OU baseline."""

import math

import pytest
import torch

from sigwgan_ou.baselines.ar1 import AR1Baseline, fit_ar1
from sigwgan_ou.data.ou import OU_CONFIGS, OUParams, simulate_ou


@pytest.mark.parametrize("name", ["main", "slow"])
def test_fit_recovers_parameters(name):
    p = OU_CONFIGS[name]
    x = simulate_ou(40_000, p, seed=21, dtype=torch.float64)
    f = fit_ar1(x, dt=0.02)
    n = f.n_pairs
    b = math.exp(-p.theta * 0.02)
    # delta-method standard errors for pooled OLS on a stationary AR(1)
    se_theta = math.sqrt((1 - b * b) / n) / (b * 0.02)
    se_sigma = p.sigma / math.sqrt(2 * n)
    assert abs(f.theta - p.theta) < 5 * se_theta
    assert abs(f.sigma - p.sigma) < 5 * se_sigma
    assert abs(f.mu - p.mu) < 0.05
    assert n == 40_000 * 50


def test_fit_is_consistent_with_ar1_coefficients():
    """fit -> (theta, mu, sigma) -> ar1_coefficients must give back (a, b, s)."""
    x = simulate_ou(5_000, OUParams(1.5, -0.3, 0.9), seed=4)
    f = fit_ar1(x, dt=0.02)
    a, b, s = f.params.ar1_coefficients(0.02)
    assert a == pytest.approx(f.a, rel=1e-10, abs=1e-12)
    assert b == pytest.approx(f.b, rel=1e-12)
    assert s == pytest.approx(f.resid_std, rel=1e-10)


def test_fit_accepts_2d_and_float32():
    x = simulate_ou(1_000, OU_CONFIGS["main"], seed=0)
    assert fit_ar1(x).theta == pytest.approx(fit_ar1(x[..., 0]).theta)


def test_fit_rejects_non_mean_reverting():
    alternating = torch.tensor([[1.0, -1.0] * 10 + [1.0]] * 3) + 0.01 * torch.randn(3, 21)
    with pytest.raises(ValueError, match="outside"):
        fit_ar1(alternating)
    # explosive growth gives b > 1
    explosive = torch.cumprod(torch.full((5, 51), 1.05), dim=1) + 0.01 * torch.randn(5, 51)
    with pytest.raises(ValueError, match="outside"):
        fit_ar1(explosive)


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        fit_ar1(torch.zeros(4, 1, 1))


def test_baseline_sample_api():
    p = OU_CONFIGS["main"]
    train = simulate_ou(10_000, p, seed=0)
    base = AR1Baseline().fit(train)
    s1 = base.sample(500, seed=3)
    s2 = base.sample(500, seed=3)
    assert s1.shape == (500, 51, 1) and s1.dtype == torch.float32
    assert torch.equal(s1, s2)
    assert torch.equal(s1, simulate_ou(500, base.params, seed=3))


def test_baseline_requires_fit():
    with pytest.raises(RuntimeError):
        AR1Baseline().sample(10)
