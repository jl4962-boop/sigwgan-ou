"""Validation figures and numeric checks for the Part 1 OU data and AR(1) baseline.

Usage (from the repository root, after generate_ou_data and fit_ar1_baseline)::

    python -m scripts.plot_ou_validation

Writes to figures/part1/:
    validation_<config>.png   6 panels: sample paths, mean, variance, ACF,
                              marginal at t = T, one-step transition
    compare_main_slow.png     paths and ACF of the two configs side by side
    validation_summary.json   z-scores of empirical vs theoretical moments,
                              AR(1) estimates and their Monte Carlo spread
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from sigwgan_ou.baselines.ar1 import fit_ar1  # noqa: E402
from sigwgan_ou.data.generate import SPLIT_SIZES  # noqa: E402
from sigwgan_ou.data.io import DEFAULT_ROOT, dataset_dir, load_meta, load_split  # noqa: E402
from sigwgan_ou.data.ou import (  # noqa: E402
    OU_CONFIGS,
    OUParams,
    make_time_grid,
    ou_autocorrelation,
    ou_mean,
    ou_variance,
    simulate_ou,
)
from sigwgan_ou.data.stats import empirical_acf, marginal_mean, marginal_variance  # noqa: E402

# Colours: reference palette slots 1-2 for the two series, ink for the theory line.
C_DATA = "#2a78d6"
C_BASE = "#eb6834"
C_THEORY = "#0b0b0b"
C_BAND = "#d9d8d4"
C_TEXT2 = "#52514e"
C_GRID = "#e8e7e3"
SURFACE = "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": C_TEXT2,
        "axes.labelcolor": C_THEORY,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.8,
        "xtick.color": C_TEXT2,
        "ytick.color": C_TEXT2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "savefig.dpi": 150,
    }
)


def mc_spread_ar1(params: OUParams, T: float, dt: float, n_rep: int, n_paths: int) -> dict:
    """Sampling distribution of the AR(1) estimates over independent training sets."""
    est = {"theta": [], "mu": [], "sigma": []}
    for r in range(n_rep):
        x = simulate_ou(n_paths, params, T=T, dt=dt, seed=10_000 + r, dtype=torch.float64)
        f = fit_ar1(x, dt)
        for k in est:
            est[k].append(getattr(f, k))
    out = {}
    for k, v in est.items():
        t = torch.tensor(v, dtype=torch.float64)
        out[k] = {"mean": t.mean().item(), "std": t.std().item()}
    out["n_rep"] = n_rep
    out["n_paths_per_rep"] = n_paths
    return out


def moment_checks(x: torch.Tensor, params: OUParams, times: torch.Tensor, dt: float) -> dict:
    """z-scores of empirical mean / variance / ACF against theory."""
    n = x.shape[0]
    th_mean = ou_mean(times, params)
    th_var = ou_variance(times, params)
    z_mean = (marginal_mean(x) - th_mean) / torch.sqrt(th_var / n)
    z_var = (marginal_variance(x) - th_var) / (th_var * math.sqrt(2.0 / (n - 1)))
    acf = empirical_acf(x)
    th_acf = ou_autocorrelation(torch.arange(acf.numel()) * dt, params)
    return {
        "n_paths": n,
        "mean_max_abs_z": z_mean.abs().max().item(),
        "mean_frac_abs_z_lt_2": (z_mean.abs() < 2).double().mean().item(),
        "var_max_abs_z": z_var.abs().max().item(),
        "var_frac_abs_z_lt_2": (z_var.abs() < 2).double().mean().item(),
        "acf_max_abs_err": (acf - th_acf).abs().max().item(),
        "acf_lag1": {"empirical": acf[1].item(), "theory": th_acf[1].item()},
    }


def plot_config(config: str, root: str, outdir: Path) -> dict:
    meta = load_meta(config, root)
    params = OU_CONFIGS[config]
    T, dt = meta["grid"]["T"], meta["grid"]["dt"]
    times = make_time_grid(T, dt, dtype=torch.float64)
    t = times.numpy()

    train = load_split(config, "train", root).double()
    test = load_split(config, "test", root).double()
    base_path = dataset_dir(config, root) / "ar1_samples.pt"
    base = torch.load(base_path, weights_only=True).double() if base_path.exists() else None
    n = train.shape[0]

    th_mean = ou_mean(times, params).numpy()
    th_var = ou_variance(times, params).numpy()
    th_sd = th_var**0.5

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4), constrained_layout=True)
    fig.suptitle(
        f"OU '{config}': θ={params.theta}, μ={params.mu}, σ={params.sigma}  ·  "
        f"train N={n}, L={len(t)}, Δ={dt}",
        fontsize=12,
        fontweight="bold",
        x=0.01,
        ha="left",
    )

    # (a) sample paths with the theoretical +-2 sd band
    ax = axes[0, 0]
    ax.fill_between(t, th_mean - 2 * th_sd, th_mean + 2 * th_sd, color=C_BAND, alpha=0.6, lw=0,
                    label="theory mean ± 2 sd")
    for i in range(12):
        ax.plot(t, train[i, :, 0].numpy(), color=C_DATA, lw=1.0, alpha=0.75,
                label="train paths (12)" if i == 0 else None)
    ax.plot(t, th_mean, color=C_THEORY, lw=1.5, ls="--", label="theory mean")
    ax.set(title="Sample paths", xlabel="t", ylabel="X_t")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    # (b) marginal mean
    ax = axes[0, 1]
    nb = base.shape[0] if base is not None else None
    if nb is not None:
        se_b = (th_var / nb) ** 0.5
        ax.fill_between(t, th_mean - 2 * se_b, th_mean + 2 * se_b, color=C_BAND, alpha=0.35, lw=0,
                        label=f"± 2 MC s.e., N={nb}")
    se = (th_var / n) ** 0.5
    ax.fill_between(t, th_mean - 2 * se, th_mean + 2 * se, color=C_BAND, alpha=0.9, lw=0,
                    label=f"± 2 MC s.e., N={n}")
    ax.plot(t, th_mean, color=C_THEORY, lw=1.5, ls="--", label="theory")
    ax.plot(t, marginal_mean(train).numpy(), color=C_DATA, label=f"train, N={n}")
    if base is not None:
        ax.plot(t, marginal_mean(base).numpy(), color=C_BASE, label=f"AR(1) baseline, N={base.shape[0]}")
    ax.set(title="Marginal mean E[X_t]", xlabel="t")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    # (c) marginal variance
    ax = axes[0, 2]
    if nb is not None:
        se_vb = th_var * (2.0 / (nb - 1)) ** 0.5
        ax.fill_between(t, th_var - 2 * se_vb, th_var + 2 * se_vb, color=C_BAND, alpha=0.35, lw=0,
                        label=f"± 2 MC s.e., N={nb}")
    se_v = th_var * (2.0 / (n - 1)) ** 0.5
    ax.fill_between(t, th_var - 2 * se_v, th_var + 2 * se_v, color=C_BAND, alpha=0.9, lw=0,
                    label=f"± 2 MC s.e., N={n}")
    ax.plot(t, th_var, color=C_THEORY, lw=1.5, ls="--", label="theory σ²/(2θ)")
    ax.plot(t, marginal_variance(train).numpy(), color=C_DATA, label=f"train, N={n}")
    if base is not None:
        ax.plot(t, marginal_variance(base).numpy(), color=C_BASE, label=f"AR(1) baseline, N={nb}")
    ax.set(title="Marginal variance Var[X_t]", xlabel="t")
    se_wide = se_vb if nb is not None else se_v
    lo = min(th_var.min() - 2 * se_wide.max(), marginal_variance(train).min().item())
    hi = max(th_var.max() + 2 * se_wide.max(), marginal_variance(train).max().item())
    if base is not None:
        lo = min(lo, marginal_variance(base).min().item())
        hi = max(hi, marginal_variance(base).max().item())
    pad = 0.15 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    # (d) autocorrelation
    ax = axes[1, 0]
    lags = torch.arange(len(t))
    h = (lags * dt).numpy()
    ax.plot(h, ou_autocorrelation(lags * dt, params).numpy(), color=C_THEORY, lw=1.5, ls="--",
            label="theory exp(−θh)")
    ax.plot(h, empirical_acf(train).numpy(), color=C_DATA, label="train")
    if base is not None:
        ax.plot(h, empirical_acf(base).numpy(), color=C_BASE, label="AR(1) baseline")
    ax.set(title="Autocorrelation ρ(h)", xlabel="lag h (time units)", ylim=(0, 1.04))
    ax.legend(loc="lower left")

    # (e) marginal at t = T vs N(mean, var)
    ax = axes[1, 1]
    xT = train[:, -1, 0].numpy()
    ax.hist(xT, bins=60, density=True, color=C_DATA, alpha=0.55, edgecolor=SURFACE, lw=0.5,
            label="train X_T")
    grid = torch.linspace(th_mean[-1] - 4.2 * th_sd[-1], th_mean[-1] + 4.2 * th_sd[-1], 400,
                          dtype=torch.float64)
    dens = torch.exp(-0.5 * ((grid - th_mean[-1]) / th_sd[-1]) ** 2) / (th_sd[-1] * math.sqrt(2 * math.pi))
    ax.plot(grid.numpy(), dens.numpy(), color=C_THEORY, lw=1.5, ls="--",
            label=f"N({th_mean[-1]:.0f}, {th_var[-1]:.3f})")
    ax.set(title=f"Marginal at t = T = {T:g}", xlabel="X_T", ylabel="density")
    ax.legend(loc="upper right")

    # (f) one-step transition
    ax = axes[1, 2]
    xk = train[:2000, :-1, 0].reshape(-1).numpy()
    xk1 = train[:2000, 1:, 0].reshape(-1).numpy()
    ax.scatter(xk[::20], xk1[::20], s=3, color=C_DATA, alpha=0.35, lw=0, label="train pairs (subsample)")
    a, b, s = params.ar1_coefficients(dt)
    line = torch.linspace(float(xk.min()), float(xk.max()), 2, dtype=torch.float64).numpy()
    ax.plot(line, a + b * line, color=C_THEORY, lw=1.5, ls="--",
            label=f"theory: a + bx, b = e^(−θΔ) = {b:.4f}")
    fit = fit_ar1(train, dt)
    ax.plot(line, fit.a + fit.b * line, color=C_BASE, lw=1.5,
            label=f"OLS fit: b̂ = {fit.b:.4f}")
    ax.set(title="One-step transition X_k → X_{k+1}", xlabel="X_k", ylabel="X_{k+1}")
    ax.legend(loc="upper left")

    path = outdir / f"validation_{config}.png"
    fig.savefig(path)
    plt.close(fig)

    summary = {
        "params": params.to_dict(),
        "train": moment_checks(train, params, times, dt),
        "test": moment_checks(test, params, times, dt),
    }
    if base is not None:
        summary["ar1_baseline_samples"] = moment_checks(base, params, times, dt)
    fit = fit_ar1(train, dt)
    summary["ar1_fit_on_train"] = {k: getattr(fit, k) for k in ("theta", "mu", "sigma", "b")}
    summary["ar1_sampling_spread"] = mc_spread_ar1(params, T, dt, n_rep=200, n_paths=SPLIT_SIZES["train"])
    print(f"wrote {path}")
    return summary


def plot_compare(root: str, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), constrained_layout=True)
    configs = list(OU_CONFIGS)
    colors = {configs[0]: C_DATA, configs[1]: C_BASE}
    for j, config in enumerate(configs):
        meta = load_meta(config, root)
        p = OU_CONFIGS[config]
        dt = meta["grid"]["dt"]
        t = make_time_grid(meta["grid"]["T"], dt, dtype=torch.float64).numpy()
        x = load_split(config, "train", root).double()
        ax = axes[j]
        for i in range(10):
            ax.plot(t, x[i, :, 0].numpy(), color=colors[config], lw=1.0, alpha=0.8)
        sd = p.stationary_std
        for sgn in (-2, 2):
            ax.axhline(sgn * sd + p.mu, color=C_THEORY, lw=1.0, ls=":")
        ax.set(title=f"'{config}' (θ={p.theta}): 10 train paths", xlabel="t", ylabel="X_t")
        ax.text(0.99, 0.02, "dotted: μ ± 2 stationary sd", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=8, color=C_TEXT2)
        lags = torch.arange(len(t))
        h = (lags * dt).numpy()
        axes[2].plot(h, ou_autocorrelation(lags * dt, p).numpy(), color=C_THEORY, lw=1.2, ls="--")
        axes[2].plot(h, empirical_acf(x).numpy(), color=colors[config], label=f"'{config}' θ={p.theta}")
    ymax = max(abs(a) for ax in axes[:2] for a in ax.get_ylim())
    for ax in axes[:2]:
        ax.set_ylim(-ymax, ymax)
    axes[2].set(title="Autocorrelation (dashed: theory)", xlabel="lag h", ylim=(0, 1.04))
    axes[2].legend(loc="lower left")
    path = outdir / "compare_main_slow.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--out", default="figures/part1")
    args = p.parse_args(argv)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    summary = {c: plot_config(c, args.root, outdir) for c in OU_CONFIGS}
    plot_compare(args.root, outdir)
    (outdir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {outdir / 'validation_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
