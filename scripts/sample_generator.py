"""Draw paths from a trained generator checkpoint (input for the Part 4 evaluation).

Usage (repository root)::

    python -m scripts.sample_generator --checkpoint models/part3/main/seed0/best.pt \
        --n 2000 --seed 2026 --out data/part3/main/seed0_best_samples.pt

The output is a bare float32 tensor of shape (n, 51, 1), the same layout as
``data/ou/<config>/test.pt``, so it can be compared with the test split
directly. Samples are drawn on CPU by default so the same seed gives the same
paths on any machine (CPU and CUDA random streams differ).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from sigwgan_ou.training import load_generator


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    model, ckpt = load_generator(a.checkpoint, a.device)
    t0 = time.perf_counter()
    x = model.sample(a.n, seed=a.seed, device=a.device).cpu()
    elapsed = time.perf_counter() - t0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(x.contiguous(), out)
    cfg = ckpt["train_config"]
    print(f"{a.checkpoint} (data={cfg['data_config']}, step={ckpt['step']}) -> {out} "
          f"shape={tuple(x.shape)} in {elapsed:.3f}s on {a.device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
