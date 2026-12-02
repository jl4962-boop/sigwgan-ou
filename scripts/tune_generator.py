"""Basic hyperparameter tuning and final training for the LSTM + Sig-W1 generator.

Three stages, each selected on the **validation** split only (test is never read):

1. ``objective``: signature level weighting x depth in {raw depth 3 (the Part 2
   default), k!-normalised depth 3, 4, 5} x dyadic window levels {0, 3}; plug-in
   estimator, generator and optimiser at their defaults, batch size ``--batch-size``
   (default 8192). Raw depth 4/5 are left out: without normalisation the extra
   levels are O(1/k!) and barely change the loss (checked in the hand-off notes).
2. ``generator``: with the stage-1 choice, LSTM noise input {iid, brownian}
   x batch size {2048, 8192} (learning rate 1e-3 as in the authors' configs).
3. ``final``: the stage-2 choice retrained with ``--final-seeds`` (default 0 1 2)
   for ``--final-n-steps`` steps; checkpoints go to ``models/part3/<config>/seed<k>/``.

Selection rule (stages 1-2): smallest mean over seeds of the best validation
score, score = 0.5 * (marginal-W1 / floor + correlation-MAE / floor) (see
``sigwgan_ou.training.metrics``). Every run is skipped if its ``history.json``
already exists, so an interrupted sweep can be restarted with the same command.

Usage (repository root)::

    python -m scripts.tune_generator --config main --stage all
    python -m scripts.tune_generator --config slow --stage objective --seeds 0 1
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path

from sigwgan_ou.models import GeneratorConfig
from sigwgan_ou.training import TrainConfig, train

STAGES = ("objective", "generator", "final")
OBJECTIVE_GRID = [dict(depth=d, normalise=n, dyadic_levels=q)
                  for d, n in [(3, False), (3, True), (4, True), (5, True)] for q in (0, 3)]
GENERATOR_GRID = {"noise_type": ["iid", "brownian"], "batch_size": [2048, 8192]}
METRIC_KEYS = ("score", "marginal_w1_ratio", "corr_mae_ratio", "cov_mae_ratio", "sigw1_val_d3_ratio",
               "ar1_theta", "var_avg", "acf_lag1")


def objective_label(c: TrainConfig) -> str:
    return f"d{c.depth}_{'norm' if c.normalise else 'raw'}_q{c.dyadic_levels}_{c.estimator}"


def generator_label(c: TrainConfig) -> str:
    return f"{c.generator.noise_type}_b{c.batch_size}_lr{c.lr:g}"


def run(cfg: TrainConfig, out: Path, verbose: bool) -> dict:
    hist = out / "history.json"
    if hist.exists():
        print(f"skip (done): {out}", flush=True)
    else:
        train(cfg, out, verbose=verbose)
    return json.loads(hist.read_text(encoding="utf-8"))["summary"]


def summarise(rows: list[dict], label_key: str) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[label_key], []).append(r)
    out = []
    for label, rs in groups.items():
        agg = {label_key: label, "n_seeds": len(rs)}
        for k in METRIC_KEYS + ("final_score", "train_time_s", "best_step"):
            vals = [r[k] for r in rs if r[k] is not None and math.isfinite(r[k])]
            agg[f"{k}_mean"] = statistics.fmean(vals) if vals else math.nan
            agg[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else math.nan
        out.append(agg)
    return sorted(out, key=lambda a: (math.isnan(a["score_mean"]), a["score_mean"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def row_from_summary(s: dict, label: str, seed: int) -> dict:
    b, f = s["best"], s["final"]
    row = {"label": label, "seed": seed, "best_step": s["best_step"], "final_score": f["score"],
           "train_time_s": s["train_time_s"], "sample_time_2000_s": s["sample_time_2000_s"]}
    row.update({k: b.get(k) for k in METRIC_KEYS})
    return row


def sweep(stage: str, base: TrainConfig, grid_cfgs: list[TrainConfig], label_fn, seeds, root: Path,
          verbose: bool) -> TrainConfig:
    rows, by_label = [], {}
    for cfg in grid_cfgs:
        for seed in seeds:
            c = replace(cfg, seed=seed)
            label = label_fn(c)
            by_label[label] = cfg
            s = run(c, root / stage / f"{label}_s{seed}", verbose)
            rows.append(row_from_summary(s, label, seed))
    write_csv(root / f"{stage}_runs.csv", rows)
    table = summarise(rows, "label")
    write_csv(root / f"{stage}_summary.csv", table)
    chosen = by_label[table[0]["label"]]
    (root / f"{stage}_selected.json").write_text(
        json.dumps({"label": table[0]["label"], "train_config": chosen.to_dict(), "summary": table[0]},
                   indent=2) + "\n", encoding="utf-8")
    print(f"[{base.data_config}] {stage}: selected {table[0]['label']} "
          f"(mean best score {table[0]['score_mean']:.3f} over {table[0]['n_seeds']} seeds)", flush=True)
    for a in table:
        print(f"   {a['label']:28s} score {a['score_mean']:.3f} +- {a['score_std']:.3f}  "
              f"W1r {a['marginal_w1_ratio_mean']:.2f}  corr_r {a['corr_mae_ratio_mean']:.2f}  "
              f"theta {a['ar1_theta_mean']:.3f}", flush=True)
    return chosen


def load_selected(root: Path, stage: str) -> TrainConfig:
    return TrainConfig.from_dict(json.loads((root / f"{stage}_selected.json").read_text())["train_config"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, choices=["main", "slow"])
    p.add_argument("--stage", required=True, choices=STAGES + ("all",))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="seeds for stages 1-2")
    p.add_argument("--final-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-steps", type=int, default=TrainConfig.n_steps)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--final-n-steps", type=int, default=None, help="default: --n-steps")
    p.add_argument("--root", default="results/part3/sweeps")
    p.add_argument("--models", default="models/part3")
    p.add_argument("--data-root", default=TrainConfig.data_root)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)

    root = Path(a.root) / a.config
    base = TrainConfig(data_config=a.config, data_root=a.data_root, n_steps=a.n_steps,
                       batch_size=a.batch_size, generator=GeneratorConfig())
    stages = STAGES if a.stage == "all" else (a.stage,)

    if "objective" in stages:
        grid = [replace(base, **kw) for kw in OBJECTIVE_GRID]
        sweep("objective", base, grid, objective_label, a.seeds, root, a.verbose)
    if "generator" in stages:
        obj = load_selected(root, "objective")
        grid = [replace(obj, generator=replace(obj.generator, noise_type=nt), batch_size=bs)
                for nt, bs in itertools.product(*GENERATOR_GRID.values())]
        sweep("generator", base, grid, generator_label, a.seeds, root, a.verbose)
    if "final" in stages:
        chosen = load_selected(root, "generator")
        if a.final_n_steps is not None:
            chosen = replace(chosen, n_steps=a.final_n_steps)
        rows = []
        for seed in a.final_seeds:
            c = replace(chosen, seed=seed)
            s = run(c, Path(a.models) / a.config / f"seed{seed}", a.verbose)
            rows.append(row_from_summary(s, generator_label(c), seed))
        write_csv(root / "final_runs.csv", rows)
        print(f"[{a.config}] final: " + ", ".join(f"seed {r['seed']}: score {r['score']:.3f}" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
