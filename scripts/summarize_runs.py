"""Print a compact table of finished training runs (best checkpoint and last step).

Usage (repository root)::

    python -m scripts.summarize_runs results/part3/probe/*/history.json
    python -m scripts.summarize_runs models/part3/*/seed*/history.json --full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COLS = [("score", "{:6.2f}"), ("marginal_w1_ratio", "{:6.2f}"), ("corr_mae_ratio", "{:6.2f}"),
        ("sigw1_val_d3_ratio", "{:6.2f}"), ("var_t0", "{:6.3f}"), ("var_avg", "{:6.3f}"),
        ("acf_lag1", "{:6.4f}"), ("ar1_theta", "{:6.3f}")]


def fmt(rec: dict) -> str:
    return " ".join(f.format(rec.get(k, float("nan"))) for k, f in COLS)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("histories", nargs="+")
    p.add_argument("--full", action="store_true", help="also print the validation summary and floors")
    a = p.parse_args(argv)
    header = " ".join(f"{k[:6]:>6s}" for k, _ in COLS)
    print(f"{'run':40s} {'which':>10s} {header}  time_s")
    shown_val = set()
    for h in a.histories:
        d = json.loads(Path(h).read_text())
        s = d["summary"]
        name = str(Path(h).parent)[-40:]
        cfg = s["config"]["data_config"]
        if a.full and cfg not in shown_val:
            shown_val.add(cfg)
            v = s["val_summary"]
            print(f"[{cfg}] validation split: var_t0={v['var_t0']:.4f} var_avg={v['var_avg']:.4f} "
                  f"acf_lag1={v['acf_lag1']:.4f} ar1_theta={v['ar1_theta']:.3f}; floors={s['floors']}")
        print(f"{name:40s} {'best@' + str(s['best_step']):>10s} {fmt(s['best'])}  {s['train_time_s']:.0f}")
        print(f"{'':40s} {'final':>10s} {fmt(s['final'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
