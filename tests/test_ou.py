"""Tests for exact OU simulation, closed-form moments and empirical statistics.

Monte Carlo checks use fixed seeds (so they are deterministic) and a
tolerance of 5 standard errors.
"""

import math

import pytest
import torch

from sigwgan_ou.data.ou import (
    DEFAULT_LENGTH,
    OU_CONFIGS,
    OUParams,
    make_time_grid,
    n_steps_from_grid,
    ou_autocorrelation,
    ou_correlation,
    ou_covariance,
    ou_covariance_matrix,
    ou_mean,
    ou_variance,
    simulate_ou,
)
from sigwgan_ou.data.stats import (
    empirical_acf,
    empirical_covariance_matrix,
    marginal_mean,
    marginal_variance,
)

MAIN = OU_CONFIGS["main"]
SLOW = OU_CONFIGS["slow"]


# --------------------------------------------------------------------- params & grid


def test_configs_match_design():
    assert (MAIN.theta, MAIN.mu, MAIN.sigma) == (1.0, 0.0, 0.5)
    assert (SLOW.theta, SLOW.mu, SLOW.sigma) == (0.2, 0.0, 0.5)
    assert MAIN.stationary_var == pytest.approx(0.125)
    assert SLOW.stationary_var == pytest.approx(0.625)


@pytest.mark.parametrize("theta,sigma", [(0.0, 0.5), (-1.0, 0.5), (1.0, 0.0), (1.0, -0.1)])
def test_invalid_params_rejected(theta, sigma):
    with pytest.raises(ValueError):
        OUParams(theta=theta, mu=0.0, sigma=sigma)


def test_default_time_grid():
    t = make_time_grid()
    assert t.shape == (DEFAULT_LENGTH,) == (51,)
    assert t[0].item() == 0.0
    assert t[-1].item() == pytest.approx(1.0)
    assert torch.allclose(t[1:] - t[:-1], torch.full((50,), 0.02), atol=1e-7)


def test_grid_must_divide():
    assert n_steps_from_grid(1.0, 0.02) == 50
    with pytest.raises(ValueError):
        n_steps_from_grid(1.0, 0.03)
    with pytest.raises(ValueError):
        n_steps_from_grid(1.0, 0.0)


def test_ar1_coefficients():
    a, b, s = MAIN.ar1_coefficients(0.02)
    assert b == pytest.approx(math.exp(-0.02))
    assert a == pytest.approx(0.0)
    assert s**2 == pytest.approx(0.125 * (1 - math.exp(-0.04)))


# --------------------------------------------------------------------- simulate_ou API


def test_shape_and_dtype():
    x = simulate_ou(7, MAIN, seed=0)
    assert x.shape == (7, 51, 1)
    assert x.dtype == torch.float32
    assert x.device.type == "cpu"
    x64 = simulate_ou(7, MAIN, seed=0, dtype=torch.float64)
    assert x64.dtype == torch.float64
    assert torch.allclose(x64.float(), x)


def test_custom_grid_shape():
    assert simulate_ou(3, MAIN, T=2.0, dt=0.1, seed=0).shape == (3, 21, 1)


def test_seed_reproducible_and_distinct():
    a = simulate_ou(100, MAIN, seed=0)
    b = simulate_ou(100, MAIN, seed=0)
    c = simulate_ou(100, MAIN, seed=1)
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


def test_generator_equivalent_to_seed():
    g = torch.Generator().manual_seed(5)
    assert torch.equal(simulate_ou(50, MAIN, generator=g), simulate_ou(50, MAIN, seed=5))


def test_seed_and_generator_exclusive():
    with pytest.raises(ValueError):
        simulate_ou(5, MAIN, seed=0, generator=torch.Generator())


def test_x0_options():
    fixed = simulate_ou(10, MAIN, x0=1.5, seed=0)
    assert torch.all(fixed[:, 0, 0] == 1.5)
    starts = torch.linspace(-1, 1, 10)
    per_path = simulate_ou(10, MAIN, x0=starts, seed=0)
    assert torch.allclose(per_path[:, 0, 0], starts)
    per_path_col = simulate_ou(10, MAIN, x0=starts[:, None], seed=0)
    assert torch.equal(per_path, per_path_col)
    with pytest.raises(ValueError):
        simulate_ou(10, MAIN, x0=torch.zeros(3), seed=0)
    with pytest.raises(ValueError):
        simulate_ou(10, MAIN, x0="uniform", seed=0)
    with pytest.raises(ValueError):
        simulate_ou(0, MAIN)


def test_same_noise_for_any_x0():
    """With a fixed seed the step noise does not depend on x0, so two runs differ
    by exactly (x0 - x0') * b^k at step k: a deterministic check of the recursion."""
    p = OUParams(theta=1.3, mu=0.4, sigma=0.7)
    x1 = simulate_ou(20, p, x0=2.0, seed=3, dtype=torch.float64)[..., 0]
    x2 = simulate_ou(20, p, x0=-1.0, seed=3, dtype=torch.float64)[..., 0]
    _, b, _ = p.ar1_coefficients(0.02)
    expected = 3.0 * b ** torch.arange(51, dtype=torch.float64)
    assert torch.allclose(x1 - x2, expected.expand(20, -1), atol=1e-12)


def test_recursion_matches_transition_formula():
    """Re-derive the noise from the output and check it is the seeded N(0,1) draw."""
    p = MAIN
    x = simulate_ou(30, p, x0=0.3, seed=11, dtype=torch.float64)[..., 0]
    a, b, s = p.ar1_coefficients(0.02)
    z_rec = (x[:, 1:] - a - b * x[:, :-1]) / s
    z = torch.randn(30, 51, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    assert torch.allclose(z_rec, z[:, 1:], atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_device():
    x = simulate_ou(100, MAIN, seed=0, device="cuda")
    assert x.device.type == "cuda" and x.shape == (100, 51, 1)
    assert torch.equal(x, simulate_ou(100, MAIN, seed=0, device="cuda"))


def test_device_argument_cpu_string_and_object():
    assert torch.equal(simulate_ou(5, MAIN, seed=0, device="cpu"),
                       simulate_ou(5, MAIN, seed=0, device=torch.device("cpu")))


# --------------------------------------------------------------------- Monte Carlo vs theory


@pytest.fixture(scope="module")
def big_stationary():
    return simulate_ou(200_000, MAIN, seed=123, dtype=torch.float64)


def test_stationary_mean_and_variance(big_stationary):
    x = big_stationary
    n = x.shape[0]
    v = MAIN.stationary_var
    for k in (0, 25, 50):
        assert abs(x[:, k, 0].mean().item() - MAIN.mu) < 5 * math.sqrt(v / n)
        assert abs(x[:, k, 0].var().item() - v) < 5 * v * math.sqrt(2 / (n - 1))


def test_stationary_autocovariance(big_stationary):
    x = big_stationary[..., 0]
    n = x.shape[0]
    v = MAIN.stationary_var
    for lag in (1, 10, 50):
        rho = math.exp(-MAIN.theta * lag * 0.02)
        cov = ((x[:, 0] - x[:, 0].mean()) * (x[:, lag] - x[:, lag].mean())).mean().item()
        # Var of the product estimator for a bivariate normal: v^2 (1 + rho^2) / n
        assert abs(cov - v * rho) < 5 * v * math.sqrt((1 + rho**2) / n)


def test_exact_at_coarse_step():
    """With dt = 0.5 an Euler scheme is badly biased; the exact scheme is not."""
    p = OUParams(theta=1.0, mu=0.0, sigma=0.5)
    n = 400_000
    x = simulate_ou(n, p, T=1.0, dt=0.5, x0=1.0, seed=7, dtype=torch.float64)[:, -1, 0]
    m_true = math.exp(-1.0)
    v_true = 0.125 * (1 - math.exp(-2.0))
    euler_var = 0.25 * 0.5 * (1 + 0.5**2)  # Euler: x_{k+1} = 0.5 x_k + 0.5*sqrt(0.5) Z
    assert abs(x.mean().item() - m_true) < 5 * math.sqrt(v_true / n)
    assert abs(x.var().item() - v_true) < 5 * v_true * math.sqrt(2 / (n - 1))
    assert abs(x.var().item() - euler_var) > 0.04  # clearly not Euler


def test_fixed_start_covariance_matrix_mc():
    p = OUParams(theta=2.0, mu=1.0, sigma=0.8)
    x = simulate_ou(100_000, p, T=1.0, dt=0.1, x0=-0.5, seed=9, dtype=torch.float64)
    t = make_time_grid(1.0, 0.1, dtype=torch.float64)
    emp_mean = marginal_mean(x)
    th_mean = ou_mean(t, p, x0=-0.5)
    th_cov = ou_covariance_matrix(t, p, x0=-0.5)
    emp_cov = empirical_covariance_matrix(x)
    n = x.shape[0]
    se_mean = torch.sqrt(torch.diagonal(th_cov) / n)
    assert torch.all((emp_mean - th_mean).abs() <= 5 * se_mean + 1e-15)
    # Var of a sample covariance (Gaussian): (C_ss C_tt + C_st^2) / n
    d = torch.diagonal(th_cov)
    se_cov = torch.sqrt((d[:, None] * d[None, :] + th_cov**2) / n)
    assert torch.all((emp_cov - th_cov).abs() <= 5 * se_cov + 1e-12)


# --------------------------------------------------------------------- closed-form functions


def test_stationary_closed_forms():
    t = make_time_grid(dtype=torch.float64)
    assert torch.allclose(ou_mean(t, MAIN), torch.zeros(51, dtype=torch.float64))
    assert torch.allclose(ou_variance(t, MAIN), torch.full((51,), 0.125, dtype=torch.float64))
    cov = ou_covariance(0.3, 0.8, MAIN)
    assert cov.item() == pytest.approx(0.125 * math.exp(-0.5))
    assert ou_correlation(0.3, 0.8, MAIN).item() == pytest.approx(math.exp(-0.5))
    assert ou_autocorrelation(0.5, MAIN).item() == pytest.approx(math.exp(-0.5))
    assert ou_autocorrelation(-0.5, SLOW).item() == pytest.approx(math.exp(-0.1))


def test_fixed_start_closed_forms():
    p = OUParams(theta=0.7, mu=2.0, sigma=0.3)
    assert ou_mean(0.0, p, x0=5.0).item() == pytest.approx(5.0)
    assert ou_variance(0.0, p, x0=5.0).item() == pytest.approx(0.0)
    assert ou_mean(1.0, p, x0=5.0).item() == pytest.approx(2.0 + 3.0 * math.exp(-0.7))
    assert ou_variance(1.0, p, x0=5.0).item() == pytest.approx(p.stationary_var * (1 - math.exp(-1.4)))
    # long horizon forgets the start
    assert ou_mean(100.0, p, x0=5.0).item() == pytest.approx(2.0)
    assert ou_variance(100.0, p, x0=5.0).item() == pytest.approx(p.stationary_var)


def test_covariance_matrix_properties():
    t = make_time_grid(dtype=torch.float64)
    for x0 in ("stationary", 0.7):
        c = ou_covariance_matrix(t, MAIN, x0=x0)
        assert c.shape == (51, 51)
        assert torch.allclose(c, c.T)
        assert torch.allclose(torch.diagonal(c), ou_variance(t, MAIN, x0=x0))
    c = ou_covariance_matrix(t, MAIN)
    assert torch.linalg.eigvalsh(c).min().item() > 0


def test_closed_forms_reject_tensor_x0():
    with pytest.raises(TypeError):
        ou_mean(0.5, MAIN, x0=torch.zeros(3))


# --------------------------------------------------------------------- empirical stats


def test_empirical_acf_basics(big_stationary):
    acf = empirical_acf(big_stationary)
    assert acf.shape == (51,)
    assert acf[0].item() == pytest.approx(1.0)
    th = ou_autocorrelation(torch.arange(51) * 0.02, MAIN)
    assert (acf - th).abs().max().item() < 0.01
    assert empirical_acf(big_stationary[..., 0], max_lag=5).shape == (6,)
    with pytest.raises(ValueError):
        empirical_acf(big_stationary, max_lag=51)


def test_stats_accept_both_layouts():
    x = simulate_ou(10, MAIN, seed=0)
    assert torch.equal(marginal_mean(x), marginal_mean(x[..., 0]))
    assert torch.equal(marginal_variance(x), marginal_variance(x[..., 0]))
    with pytest.raises(ValueError):
        marginal_mean(torch.zeros(4, 5, 2))
