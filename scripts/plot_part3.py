"""Part 3 figures: training curves, sweep summaries and a validation-split sanity check.

Usage (repository root, after ``scripts.tune_generator``)::

    python -m scripts.plot_part3 --configs main slow

Writes to ``figures/part3/``:

* ``<config>_training_curves.png``  - final runs: batch Sig-W1 and the validation
  ratios (metric / noise floor) against the training step; dots mark the kept checkpoint;
* ``<config>_sweeps.png``           - mean +- std (over seeds) of the best validation score
  for every setting of the two tuning stages;
* ``<config>_val_check.png``        - seed-0 best checkpoint vs the validation split:
  sample paths, marginal variance and autocorrelation against OU theory;
* ``part3_summary.json``            - the numbers behind the figures.

Only the validation split is used; the test split is reserved for Part 4.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from sigwgan_ou.data import (OU_CONFIGS, empirical_acf, load_split, make_time_grid, marginal_variance,
                             ou_autocorrelation, ou_variance)
from sigwgan_ou.training import ValidationMonitor, load_generator

C_REAL, C_FAKE, C_THEORY, C_ALT, C_GRID, C_TEXT = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#d9d9d9", "#666666"
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.grid(True, color=C_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_TEXT)
    ax.tick_params(colors=C_TEXT, labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=C_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=C_TEXT)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_curves(config: str, models: Path, out: Path) -> dict:
    runs = sorted((models / config).glob("seed*/history.json"))
    if not runs:
        return {}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    panels = [("train_sigw1_plugin", "Sig-W1 on training batches", True),
              ("marginal_w1_ratio", "Marginal W1 / floor (val)", False),
              ("corr_mae_ratio", "Correlation MAE / floor (val)", False),
              ("sigw1_val_d3_ratio", "Sig-W1 (depth 3) / floor (val)", False)]
    info = {}
    for i, path in enumerate(runs):
        d = json.loads(path.read_text())
        hist, s = d["history"], d["summary"]
        color = SEED_COLORS[i % len(SEED_COLORS)]
        seed = s["config"]["seed"]
        info[f"seed{seed}"] = {"best_step": s["best_step"], "best": s["best"], "train_time_s": s["train_time_s"],
                               "sample_time_2000_s": s["sample_time_2000_s"], "device": s["device_name"]}
        for ax, (key, title, logy) in zip(axes, panels):
            pts = [(h["step"], h[key]) for h in hist if key in h]
            ax.plot(*zip(*pts), color=color, linewidth=1.6, label=f"seed {seed}")
            best = next(h for h in hist if h["step"] == s["best_step"])
            if key in best:
                ax.plot([s["best_step"]], [best[key]], "o", color=color, markersize=6,
                        markeredgecolor="white", markeredgewidth=1.2)
            if logy:
                ax.set_yscale("log")
    for ax, (key, title, logy) in zip(axes, panels):
        style(ax, title, "training step")
        if not logy:
            ax.axhline(1.0, color=C_TEXT, linewidth=1, linestyle="--")
            ax.set_ylim(bottom=0)
    axes[1].set_ylim(0, 6)
    axes[2].set_ylim(0, 6)
    axes[3].set_ylim(0, 6)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{config}: final training runs (dashed line = real-vs-real noise floor; dot = kept checkpoint)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"{config}_training_curves.png", dpi=150)
    plt.close(fig)
    return info


def plot_sweeps(config: str, sweeps: Path, out: Path) -> dict:
    stages = [s for s in ("objective", "generator") if (sweeps / config / f"{s}_summary.csv").exists()]
    if not stages:
        return {}
    fig, axes = plt.subplots(1, len(stages), figsize=(6.5 * len(stages), 3.8), squeeze=False)
    info = {}
    for ax, stage in zip(axes[0], stages):
        rows = read_csv(sweeps / config / f"{stage}_summary.csv")
        rows = sorted(rows, key=lambda r: -float(r["score_mean"]))  # best setting at the top
        sel = json.loads((sweeps / config / f"{stage}_selected.json").read_text())["label"]
        labels = [r["label"] for r in rows]
        means = [float(r["score_mean"]) for r in rows]
        stds = [float(r["score_std"]) if r["score_std"] not in ("nan", "") else 0.0 for r in rows]
        colors = [C_FAKE if lab == sel else C_REAL for lab in labels]
        y = range(len(rows))
        ax.barh(list(y), means, xerr=stds, color=colors, height=0.7, error_kw={"ecolor": C_TEXT, "elinewidth": 1})
        ax.set_yticks(list(y), labels, fontsize=8)
        ax.axvline(1.0, color=C_TEXT, linewidth=1, linestyle="--")
        style(ax, f"{config} - stage '{stage}' (orange = selected)", "best validation score (1 = noise floor)")
        info[stage] = {"selected": sel, "rows": rows}
    fig.tight_layout()
    fig.savefig(out / f"{config}_sweeps.png", dpi=150)
    plt.close(fig)
    return info


@torch.no_grad()
def plot_val_check(config: str, models: Path, data_root: str, out: Path) -> dict:
    ckpt = models / config / "seed0" / "best.pt"
    if not ckpt.exists():
        return {}
    model, meta = load_generator(ckpt, "cpu")
    val = load_split(config, "val", data_root)
    train = load_split(config, "train", data_root)
    fake = model.sample(10_000, seed=2026, device="cpu")
    params = OU_CONFIGS[config]
    times = make_time_grid(dtype=torch.float64)
    lags = torch.arange(26)
    metrics = ValidationMonitor(train, val, dt=0.02)(fake)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    lo = min(val[:60].min().item(), fake[:60].min().item())
    hi = max(val[:60].max().item(), fake[:60].max().item())
    for ax, x, c, title in [(axes[0], val, C_REAL, "60 validation paths"),
                            (axes[1], fake, C_FAKE, "60 generated paths (seed-0 model)")]:
        ax.plot(times.numpy(), x[:60, :, 0].T.numpy(), color=c, linewidth=0.7, alpha=0.6)
        ax.set_ylim(lo, hi)
        style(ax, title, "t")
    axes[2].plot(times.numpy(), marginal_variance(val).numpy(), color=C_REAL, linewidth=2, label="validation")
    axes[2].plot(times.numpy(), marginal_variance(fake).numpy(), color=C_FAKE, linewidth=2, label="generated")
    axes[2].plot(times.numpy(), ou_variance(times, params).numpy(), color=C_THEORY, linewidth=2,
                 linestyle="--", label="OU theory")
    axes[2].set_ylim(0, 1.6 * params.stationary_var)
    style(axes[2], "Var[X_t]", "t")
    axes[2].legend(fontsize=8, frameon=False)
    h = (lags * 0.02).double()
    axes[3].plot(h.numpy(), empirical_acf(val, 25).numpy(), color=C_REAL, linewidth=2, label="validation")
    axes[3].plot(h.numpy(), empirical_acf(fake, 25).numpy(), color=C_FAKE, linewidth=2, label="generated")
    axes[3].plot(h.numpy(), ou_autocorrelation(h, params).numpy(), color=C_THEORY, linewidth=2,
                 linestyle="--", label=r"$e^{-\theta h}$")
    style(axes[3], "autocorrelation vs lag h", "lag h")
    axes[3].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{config}: best checkpoint (step {meta['step']}) vs validation split - "
                 f"W1/floor {metrics['marginal_w1_ratio']:.2f}, corr/floor {metrics['corr_mae_ratio']:.2f}, "
                 f"implied theta {metrics['ar1_theta']:.3f} (true {params.theta})",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"{config}_val_check.png", dpi=150)
    plt.close(fig)
    return {"checkpoint": str(ckpt), "step": meta["step"], "metrics_10000_samples_seed2026": metrics}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=["main", "slow"])
    p.add_argument("--models", default="models/part3")
    p.add_argument("--sweeps", default="results/part3/sweeps")
    p.add_argument("--data-root", default="data/ou")
    p.add_argument("--out", default="figures/part3")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for config in a.configs:
        summary[config] = {
            "final_runs": plot_curves(config, Path(a.models), out),
            "sweeps": plot_sweeps(config, Path(a.sweeps), out),
            "val_check": plot_val_check(config, Path(a.models), a.data_root, out),
        }
    (out / "part3_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"figures written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
