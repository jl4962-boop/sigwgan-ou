"""Parametric OU baseline: fit an AR(1) by OLS, map it to (theta, mu, sigma), re-simulate.

Sampling an OU process on a grid of step dt gives exactly an AR(1):

    X_{k+1} = a + b X_k + eps_k,  eps_k ~ N(0, s^2),
    b = exp(-theta dt),  a = mu (1 - b),  s^2 = sigma^2/(2 theta) (1 - b^2).

So we regress X_{k+1} on X_k, pooling every consecutive pair from every
training path, and invert:

    theta_hat = -log(b_hat) / dt
    mu_hat    = a_hat / (1 - b_hat)
    sigma_hat = s_hat * sqrt(2 theta_hat / (1 - b_hat^2))

The baseline then simulates from OUParams(theta_hat, mu_hat, sigma_hat) with
the exact scheme and a stationary start under the fitted parameters.

Because the model class is correct, this is a strong reference: a generator
trained on the same data should be compared against it, not expected to beat it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

from ..data.ou import DEFAULT_DT, DEFAULT_T, OUParams, simulate_ou
from ..data.stats import as_2d


@dataclass(frozen=True)
class AR1Fit:
    """Result of the pooled OLS fit and the implied OU parameters."""

    a: float  # intercept
    b: float  # slope (= exp(-theta dt))
    resid_std: float  # s_hat, residual std with n - 2 degrees of freedom
    dt: float
    n_pairs: int
    theta: float
    mu: float
    sigma: float

    @property
    def params(self) -> OUParams:
        return OUParams(theta=self.theta, mu=self.mu, sigma=self.sigma)

    def to_dict(self) -> dict:
        return asdict(self)


def fit_ar1(paths: torch.Tensor, dt: float = DEFAULT_DT) -> AR1Fit:
    """Fit X_{k+1} = a + b X_k + eps by OLS on all consecutive pairs of ``paths``.

    ``paths`` has shape (N, L, 1) or (N, L). Raises ``ValueError`` if the
    fitted slope is outside (0, 1), where no OU process matches.
    """
    x = as_2d(paths).double()
    if x.shape[1] < 2:
        raise ValueError("need at least 2 time points per path")
    prev = x[:, :-1].reshape(-1)
    nxt = x[:, 1:].reshape(-1)
    n = prev.numel()
    if n < 3:
        raise ValueError("need at least 3 transition pairs")

    pm, nm = prev.mean(), nxt.mean()
    sxx = ((prev - pm) ** 2).sum()
    sxy = ((prev - pm) * (nxt - nm)).sum()
    b = (sxy / sxx).item()
    a = (nm - b * pm).item()
    resid = nxt - a - b * prev
    s = math.sqrt((resid**2).sum().item() / (n - 2))

    if not (0.0 < b < 1.0):
        raise ValueError(
            f"fitted AR(1) slope b={b:.6f} is outside (0, 1); data are not consistent "
            "with a mean-reverting OU process at this step size"
        )
    theta = -math.log(b) / dt
    mu = a / (1.0 - b)
    sigma = s * math.sqrt(2.0 * theta / (1.0 - b * b))
    return AR1Fit(a=a, b=b, resid_std=s, dt=dt, n_pairs=n, theta=theta, mu=mu, sigma=sigma)


class AR1Baseline:
    """Fit-then-simulate baseline with the same interface shape as a generator.

    >>> base = AR1Baseline(dt=0.02).fit(train)       # train: (N, 51, 1)
    >>> fake = base.sample(2000, seed=3)              # (2000, 51, 1)
    """

    def __init__(self, T: float = DEFAULT_T, dt: float = DEFAULT_DT) -> None:
        self.T = T
        self.dt = dt
        self.fit_result: AR1Fit | None = None

    def fit(self, paths: torch.Tensor) -> "AR1Baseline":
        self.fit_result = fit_ar1(paths, dt=self.dt)
        return self

    @property
    def params(self) -> OUParams:
        if self.fit_result is None:
            raise RuntimeError("call fit() first")
        return self.fit_result.params

    def sample(
        self,
        n_paths: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Draw paths of shape (n_paths, L, 1) from the fitted OU, stationary start."""
        return simulate_ou(
            n_paths,
            self.params,
            T=self.T,
            dt=self.dt,
            x0="stationary",
            seed=seed,
            generator=generator,
            device=device,
            dtype=dtype,
        )
