"""Train the default-loss controls without reading test data.

Paired to each committed Part 3 run: same seed, generator, batch, optimiser,
3000 steps and validation-only checkpoint selection. Only depth, factorial
weights and windows change, together, to (3, False, 0). This is a combined
objective ablation, not evidence for an individual modification.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from sigwgan_ou.data.io import load_split, tensor_sha256
from sigwgan_ou.training import TrainConfig, train


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configs', nargs='+', choices=['main','slow'], default=['main','slow'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0,1,2])
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    for config in a.configs:
        for seed in a.seeds:
            src = Path(f'models/part3/{config}/seed{seed}/history.json')
            original = json.loads(src.read_text())['summary']
            cfg = TrainConfig.from_dict(original['config'])
            for split in ('train','val'):
                if tensor_sha256(load_split(config, split, cfg.data_root)) != original['data_sha256'][split]:
                    raise ValueError(f'{config}/{split}: source-run data checksum mismatch')
            cfg.depth, cfg.normalise, cfg.dyadic_levels = 3, False, 0
            cfg.device = a.device
            dst = Path(f'models/part4/default_loss/{config}/seed{seed}')
            if (dst/'history.json').exists():
                saved = json.loads((dst/'history.json').read_text())['summary']['config']
                if saved != cfg.to_dict() or not (dst/'best.pt').exists():
                    raise ValueError(f'{dst}: incompatible/incomplete existing run')
                print(f'reuse completed {dst}', flush=True)
                continue
            if dst.exists() and any(dst.iterdir()):
                raise ValueError(f'{dst} is not empty')
            print(f'TRAIN {config} seed={seed} B={cfg.batch_size}', flush=True)
            train(cfg, dst)
            # Only best is needed; retain the complete history/config as provenance.
            (dst/'final.pt').unlink()
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
