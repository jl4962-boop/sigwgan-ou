"""Ornstein-Uhlenbeck (OU) process: exact simulation and closed-form moments.

The OU process solves

    dX_t = theta * (mu - X_t) dt + sigma dW_t,     theta > 0, sigma > 0.

Its transition over a step of length ``dt`` is Gaussian and known in closed form:

    X_{t+dt} | X_t ~ N( mu + (X_t - mu) * exp(-theta dt),
                        sigma^2 / (2 theta) * (1 - exp(-2 theta dt)) ).

``simulate_ou`` uses this transition directly, so the simulated paths have
exactly the OU finite-dimensional distributions on the grid, with no
discretisation error (unlike Euler-Maruyama). All functions are written in
torch and accept a ``device`` argument.

Conventions shared with the rest of the project
-----------------------------------------------
* A batch of paths is a tensor of shape ``(N, L, 1)``: N paths, L time points,
  1 channel. Only the values are stored; the time grid is implied by
  ``(T, dt)`` and can be rebuilt with :func:`make_time_grid`.
* Default grid: ``T = 1.0``, ``dt = 0.02`` -> 50 steps, ``L = 51`` points,
  ``t_k = k * dt`` for ``k = 0..50``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Union

import torch

DEFAULT_T: float = 1.0
DEFAULT_DT: float = 0.02
DEFAULT_LENGTH: int = 51  # number of grid points including t = 0

# Initial-condition spec: "stationary", a number (deterministic start),
# or a tensor of shape (N,) / (N, 1) giving one start value per path.
X0Spec = Union[str, float, int, torch.Tensor]


@dataclass(frozen=True)
class OUParams:
    """Parameters of dX = theta (mu - X) dt + sigma dW."""

    theta: float
    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not (self.theta > 0):
            raise ValueError(f"theta must be > 0, got {self.theta}")
        if not (self.sigma > 0):
            raise ValueError(f"sigma must be > 0, got {self.sigma}")

    @property
    def stationary_var(self) -> float:
        """Variance of the stationary law N(mu, sigma^2 / (2 theta))."""
        return self.sigma**2 / (2.0 * self.theta)

    @property
    def stationary_std(self) -> float:
        return math.sqrt(self.stationary_var)

    def ar1_coefficients(self, dt: float) -> tuple[float, float, float]:
        """Exact AR(1) form X_{k+1} = a + b X_k + s * Z of the sampled process.

        Returns ``(a, b, s)`` with b = exp(-theta dt), a = mu (1 - b),
        s^2 = sigma^2 / (2 theta) (1 - b^2).
        """
        b = math.exp(-self.theta * dt)
        a = self.mu * (1.0 - b)
        s = math.sqrt(self.stationary_var * (1.0 - b * b))
        return a, b, s

    def to_dict(self) -> dict:
        return asdict(self)


# Named parameter sets used by the experiments.
OU_CONFIGS: dict[str, OUParams] = {
    "main": OUParams(theta=1.0, mu=0.0, sigma=0.5),  # main experiment
    "slow": OUParams(theta=0.2, mu=0.0, sigma=0.5),  # slow mean reversion
}


def n_steps_from_grid(T: float = DEFAULT_T, dt: float = DEFAULT_DT) -> int:
    """Number of steps T / dt, checking that dt divides T."""
    if T <= 0 or dt <= 0:
        raise ValueError(f"T and dt must be positive, got T={T}, dt={dt}")
    n = round(T / dt)
    if n < 1 or abs(n * dt - T) > 1e-9 * max(1.0, T):
        raise ValueError(f"dt={dt} does not divide T={T}")
    return n


def make_time_grid(
    T: float = DEFAULT_T,
    dt: float = DEFAULT_DT,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Time points ``t_k = k * dt``, k = 0..T/dt. Shape ``(L,)``."""
    n = n_steps_from_grid(T, dt)
    return torch.arange(n + 1, device=device, dtype=torch.float64).mul(dt).to(dtype)


def _make_generator(seed: int | None, device: torch.device) -> torch.Generator | None:
    if seed is None:
        return None
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


@torch.no_grad()
def simulate_ou(
    n_paths: int,
    params: OUParams,
    *,
    T: float = DEFAULT_T,
    dt: float = DEFAULT_DT,
    x0: X0Spec = "stationary",
    seed: int | None = None,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Simulate OU paths exactly on the grid ``0, dt, ..., T``.

    Parameters
    ----------
    n_paths : number of paths N.
    params : OU parameters.
    T, dt : horizon and step; ``dt`` must divide ``T``.
    x0 : ``"stationary"`` (default) draws X_0 ~ N(mu, sigma^2/(2 theta));
        a number gives a deterministic start; a tensor of shape (N,) or (N, 1)
        gives one start per path.
    seed : if given, a fresh ``torch.Generator`` on ``device`` is seeded with it.
        Mutually exclusive with ``generator``.
    generator : an existing ``torch.Generator`` (must live on ``device``).
    device : where to simulate; default CPU.
    dtype : dtype of the returned tensor. Internally the recursion runs in
        float64 and is cast at the end.

    Returns
    -------
    Tensor of shape ``(N, L, 1)`` with ``L = T/dt + 1``.

    Notes
    -----
    Random numbers are drawn in one call as a standard-normal tensor ``Z`` of
    shape ``(N, L)``: column 0 drives the stationary start (unused otherwise,
    so the increment noise is the same whichever ``x0`` is chosen) and columns
    1..L-1 drive the steps. CPU and CUDA generators produce different streams,
    so the same seed gives identical data only on the same device type.
    """
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")
    if seed is not None and generator is not None:
        raise ValueError("pass either seed or generator, not both")

    device = torch.device(device) if device is not None else torch.device("cpu")
    n_steps = n_steps_from_grid(T, dt)
    if generator is None:
        generator = _make_generator(seed, device)

    a, b, s = params.ar1_coefficients(dt)
    work = torch.float64

    z = torch.randn(n_paths, n_steps + 1, generator=generator, device=device, dtype=work)

    if isinstance(x0, str):
        if x0 != "stationary":
            raise ValueError(f"unknown x0 spec {x0!r}; use 'stationary', a number or a tensor")
        start = params.mu + params.stationary_std * z[:, 0]
    elif isinstance(x0, torch.Tensor):
        start = x0.to(device=device, dtype=work).reshape(-1)
        if start.numel() != n_paths:
            raise ValueError(f"x0 tensor has {start.numel()} values, expected {n_paths}")
    else:
        start = torch.full((n_paths,), float(x0), device=device, dtype=work)

    x = torch.empty(n_paths, n_steps + 1, device=device, dtype=work)
    x[:, 0] = start
    for k in range(n_steps):
        x[:, k + 1] = a + b * x[:, k] + s * z[:, k + 1]

    return x.to(dtype).unsqueeze(-1)


# ---------------------------------------------------------------------------
# Closed-form moments
# ---------------------------------------------------------------------------
# For X_0 ~ N(m0, v0) independent of W (m0 = x0, v0 = 0 for a fixed start;
# m0 = mu, v0 = sigma^2/(2 theta) for the stationary start):
#   E[X_t]          = mu + (m0 - mu) exp(-theta t)
#   Var[X_t]        = v0 exp(-2 theta t) + sigma^2/(2 theta) (1 - exp(-2 theta t))
#   Cov[X_s, X_t]   = exp(-theta |t - s|) Var[X_{min(s, t)}]
# Under the stationary start these reduce to mu, sigma^2/(2 theta) and
# sigma^2/(2 theta) exp(-theta |t - s|), and the autocorrelation at lag h
# is exp(-theta h).


def _initial_moments(params: OUParams, x0: X0Spec) -> tuple[float, float]:
    if isinstance(x0, str):
        if x0 != "stationary":
            raise ValueError(f"unknown x0 spec {x0!r}")
        return params.mu, params.stationary_var
    if isinstance(x0, torch.Tensor):
        raise TypeError("closed-form moments need x0='stationary' or a single number")
    return float(x0), 0.0


def _as_times(t, device, dtype) -> torch.Tensor:
    return torch.as_tensor(t, device=device, dtype=torch.float64).to(dtype)


def ou_mean(
    t,
    params: OUParams,
    x0: X0Spec = "stationary",
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """E[X_t] for each entry of ``t`` (same shape as ``t``)."""
    m0, _ = _initial_moments(params, x0)
    t = _as_times(t, device, torch.float64)
    out = params.mu + (m0 - params.mu) * torch.exp(-params.theta * t)
    return out.to(dtype)


def ou_variance(
    t,
    params: OUParams,
    x0: X0Spec = "stationary",
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Var[X_t] for each entry of ``t``."""
    _, v0 = _initial_moments(params, x0)
    t = _as_times(t, device, torch.float64)
    decay = torch.exp(-2.0 * params.theta * t)
    out = v0 * decay + params.stationary_var * (1.0 - decay)
    return out.to(dtype)


def ou_covariance(
    s,
    t,
    params: OUParams,
    x0: X0Spec = "stationary",
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Cov[X_s, X_t], broadcasting ``s`` against ``t``."""
    s = _as_times(s, device, torch.float64)
    t = _as_times(t, device, torch.float64)
    var_min = ou_variance(torch.minimum(s, t), params, x0, device=device)
    out = torch.exp(-params.theta * (t - s).abs()) * var_min
    return out.to(dtype)


def ou_covariance_matrix(
    times,
    params: OUParams,
    x0: X0Spec = "stationary",
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """L x L covariance matrix of (X_{t_0}, ..., X_{t_{L-1}})."""
    times = _as_times(times, device, torch.float64)
    return ou_covariance(times[:, None], times[None, :], params, x0, device=device, dtype=dtype)


def ou_correlation(
    s,
    t,
    params: OUParams,
    x0: X0Spec = "stationary",
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Corr[X_s, X_t]. Undefined (NaN) where a variance is zero, e.g. s=0 with a fixed start."""
    cov = ou_covariance(s, t, params, x0, device=device)
    vs = ou_variance(s, params, x0, device=device)
    vt = ou_variance(t, params, x0, device=device)
    return (cov / torch.sqrt(vs * vt)).to(dtype)


def ou_autocorrelation(
    lags,
    params: OUParams,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Stationary autocorrelation function rho(h) = exp(-theta |h|).

    ``lags`` are in time units (multiply step lags by ``dt``).
    """
    h = _as_times(lags, device, torch.float64)
    return torch.exp(-params.theta * h.abs()).to(dtype)
