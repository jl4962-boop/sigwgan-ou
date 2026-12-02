"""Train one LSTM generator with the Sig-W1 loss.

Usage (from the repository root, after ``python -m scripts.generate_ou_data``)::

    python -m scripts.train_generator --config main --out results/part3/runs/main_s0
    python -m scripts.train_generator --config slow --batch-size 2048 --seed 1 --out ...
    python -m scripts.train_generator --config main --depth 3 --no-normalise --dyadic-levels 0 \
        --batch-size 1024 --out ...                      # the plain Part 2 loss
    python -m scripts.train_generator --config-json path/to/train_config.json --out ...

Defaults are the configuration selected by the Part 3 tuning (depth 5, k!-normalised,
dyadic windows q = 3, i.i.d. noise, batch 8192, 3000 steps); slow used batch 2048.
Writes ``best.pt``, ``final.pt`` and ``history.json`` to ``--out`` (see
``sigwgan_ou.training.trainer.train``). Uses CUDA when available.
"""

from __future__ import annotations

import argparse
import json
import sys

from sigwgan_ou.models import GeneratorConfig
from sigwgan_ou.training import TrainConfig, train


def build_parser() -> argparse.ArgumentParser:
    d, g = TrainConfig(), GeneratorConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory for checkpoints and history")
    p.add_argument("--config-json", help="TrainConfig as JSON (other flags are then ignored)")
    p.add_argument("--config", dest="data_config", default=d.data_config, choices=["main", "slow"])
    p.add_argument("--data-root", default=d.data_root)
    p.add_argument("--depth", type=int, default=d.depth)
    p.add_argument("--normalise", action=argparse.BooleanOptionalAction, default=d.normalise,
                   help="k!-normalise signature levels (default on; --no-normalise for the Part 2 loss)")
    p.add_argument("--estimator", default=d.estimator, choices=["plugin", "unbiased"])
    p.add_argument("--value-std", type=float, default=None,
                   help="scale path values inside the loss so the training split has this std (authors' Scale)")
    p.add_argument("--dyadic-levels", type=int, default=d.dyadic_levels,
                   help="add Sig-W1 of dyadic sub-windows, levels 0..q (0 = Part 2 full-path loss only)")
    p.add_argument("--noise-type", default=g.noise_type, choices=["iid", "brownian"])
    p.add_argument("--noise-dim", type=int, default=g.noise_dim)
    p.add_argument("--hidden-dim", type=int, default=g.hidden_dim)
    p.add_argument("--num-layers", type=int, default=g.num_layers)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--n-steps", type=int, default=d.n_steps)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--lr-step", type=int, default=d.lr_step)
    p.add_argument("--lr-gamma", type=float, default=d.lr_gamma)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--n-eval", type=int, default=d.n_eval)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device)
    p.add_argument("--slow-signature", action="store_true", help="use Part 2's sequential signature")
    p.add_argument("--quiet", action="store_true")
    return p


def config_from_args(a: argparse.Namespace) -> TrainConfig:
    if a.config_json:
        with open(a.config_json, encoding="utf-8") as f:
            return TrainConfig.from_dict(json.load(f))
    gen = GeneratorConfig(noise_dim=a.noise_dim, hidden_dim=a.hidden_dim, num_layers=a.num_layers,
                          noise_type=a.noise_type)
    return TrainConfig(
        data_config=a.data_config, data_root=a.data_root, depth=a.depth, normalise=a.normalise,
        estimator=a.estimator, dyadic_levels=a.dyadic_levels, value_std=a.value_std, generator=gen,
        batch_size=a.batch_size, n_steps=a.n_steps, lr=a.lr, lr_step=a.lr_step, lr_gamma=a.lr_gamma,
        grad_clip=a.grad_clip, eval_every=a.eval_every, n_eval=a.n_eval, seed=a.seed, device=a.device,
        fast_signature=not a.slow_signature,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    result = train(cfg, args.out, verbose=not args.quiet)
    s = result["summary"]
    b = s["best"]
    print(json.dumps({
        "out": args.out, "device": s["device_name"], "best_step": s["best_step"],
        "best_score": b["score"], "marginal_w1_ratio": b["marginal_w1_ratio"],
        "corr_mae_ratio": b["corr_mae_ratio"], "ar1_theta": b["ar1_theta"],
        "train_time_s": round(s["train_time_s"], 1), "sample_time_2000_s": round(s["sample_time_2000_s"], 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
