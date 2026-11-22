"""Generate the Part 1 OU datasets.

Usage (from the repository root)::

    python -m scripts.generate_ou_data                 # both configs, CPU, data/ou/
    python -m scripts.generate_ou_data --configs main  # only the main config
    python -m scripts.generate_ou_data --check         # regenerate in memory and compare
                                                       # with the checksums in meta.json

Output: data/ou/<config>/{train,val,test}.pt and meta.json.
Generate on CPU (the default) to get bit-identical data on any machine:
CPU and CUDA random streams differ, so --device cuda gives different numbers.
"""

from __future__ import annotations

import argparse
import sys

from sigwgan_ou.data.generate import SPLIT_SIZES, generate_ou_dataset, generate_split
from sigwgan_ou.data.io import DEFAULT_ROOT, SPLITS, load_meta, tensor_sha256
from sigwgan_ou.data.ou import OU_CONFIGS


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(DEFAULT_ROOT), help="output root (default: data/ou)")
    p.add_argument("--configs", nargs="+", default=list(OU_CONFIGS), choices=list(OU_CONFIGS))
    p.add_argument("--device", default="cpu", help="simulation device (default: cpu)")
    p.add_argument("--check", action="store_true", help="verify existing files against meta.json")
    return p.parse_args(argv)


def check(config: str, root: str, device: str) -> bool:
    meta = load_meta(config, root)
    ok = True
    for split in SPLITS:
        x = generate_split(OU_CONFIGS[config], split, device=device)
        expected = meta["splits"][split]["sha256"]
        got = tensor_sha256(x)
        match = got == expected
        ok &= match
        print(f"  {config}/{split}: {'OK' if match else 'MISMATCH'}")
    return ok


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.check:
        ok = all(check(c, args.root, args.device) for c in args.configs)
        print("all splits reproduce exactly" if ok else "checksum mismatch (different device or torch version?)")
        return 0 if ok else 1

    for config in args.configs:
        meta = generate_ou_dataset(config, args.root, device=args.device)
        p = meta["params"]
        print(
            f"[{config}] theta={p['theta']} mu={p['mu']} sigma={p['sigma']} "
            f"(stationary var {meta['stationary_var']:.4f})"
        )
        for split in SPLITS:
            s = meta["splits"][split]
            print(f"  {split:5s} shape={tuple(s['shape'])} seed={s['seed']} sha256={s['sha256'][:12]}...")
    total = sum(SPLIT_SIZES.values())
    print(f"wrote {len(args.configs)} config(s) x {total} paths to {args.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
