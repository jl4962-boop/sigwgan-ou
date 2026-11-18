"""Fit the parametric AR(1)/OU baseline on each training set and sample from it.

Usage (from the repository root, after generate_ou_data)::

    python -m scripts.fit_ar1_baseline

For each config writes to data/ou/<config>/:
    ar1_fit.json          fitted a, b, residual std and implied theta, mu, sigma
    ar1_samples.pt        float32 tensor (2000, 51, 1), seed 3, for comparing with test.pt
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from sigwgan_ou.baselines.ar1 import AR1Baseline
from sigwgan_ou.data.generate import BASELINE_SEED, SPLIT_SIZES
from sigwgan_ou.data.io import DEFAULT_ROOT, dataset_dir, load_meta, load_split
from sigwgan_ou.data.ou import OU_CONFIGS


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--configs", nargs="+", default=list(OU_CONFIGS), choices=list(OU_CONFIGS))
    p.add_argument("--n-samples", type=int, default=SPLIT_SIZES["test"])
    p.add_argument("--seed", type=int, default=BASELINE_SEED)
    args = p.parse_args(argv)

    for config in args.configs:
        meta = load_meta(config, args.root)
        T, dt = meta["grid"]["T"], meta["grid"]["dt"]
        train = load_split(config, "train", args.root)
        base = AR1Baseline(T=T, dt=dt).fit(train)
        fit = base.fit_result
        samples = base.sample(args.n_samples, seed=args.seed)

        out = dataset_dir(config, args.root)
        torch.save(samples, out / "ar1_samples.pt")
        record = {
            "config": config,
            "true_params": meta["params"],
            "fit": fit.to_dict(),
            "fitted_on": "train",
            "samples": {"file": "ar1_samples.pt", "shape": list(samples.shape), "seed": args.seed},
        }
        (out / "ar1_fit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        tp = meta["params"]
        print(f"[{config}] pairs={fit.n_pairs}")
        for k in ("theta", "mu", "sigma"):
            print(f"  {k:5s} true={tp[k]:<6} fitted={getattr(fit, k):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
