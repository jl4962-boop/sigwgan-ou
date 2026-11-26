"""Run Part 2 diagnostics: python -m scripts.validate_signatures."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from sigwgan_ou.data import load_split, make_time_grid
from sigwgan_ou.signatures import SigWassersteinLoss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', choices=['main', 'slow'], default='main')
    parser.add_argument('--output', default='figures/part2')
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train, val = load_split(args.config, 'train'), load_split(args.config, 'val')
    # Test split is deliberately held out for final evaluation.
    cases = {'validation': val, 'mean +0.5': val + .5, 'scale x1.5': val * 1.5,
             'time shuffled': val[:, torch.randperm(val.shape[1])]}
    results = {}
    with torch.no_grad():
        for depth in (2, 3, 4):
            loss = SigWassersteinLoss(train, depth, times=make_time_grid())
            results[str(depth)] = {name: loss(paths).item() for name, paths in cases.items()}

    # A tiny LSTM checks the integration contract, not full model quality.
    lstm = torch.nn.LSTM(3, 8, batch_first=True)
    head = torch.nn.Linear(8, 1)
    params = list(lstm.parameters()) + list(head.parameters())
    optimizer = torch.optim.Adam(params, lr=.01)
    loss = SigWassersteinLoss(train, times=make_time_grid())
    noise = torch.randn(64, train.shape[1], 3)
    history, gradient_norms = [], {}
    for step in range(61):
        optimizer.zero_grad()
        value = loss(head(lstm(noise)[0]))
        history.append(value.item())
        if step == 60:
            break
        value.backward()
        if step == 0:
            for prefix, model in [('lstm', lstm), ('head', head)]:
                for name, p in model.named_parameters():
                    if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.norm() == 0:
                        raise RuntimeError(f'Invalid gradient: {prefix}.{name}')
                    gradient_norms[f'{prefix}.{name}'] = p.grad.norm().item()
        optimizer.step()
    if not history[-1] < history[0]:
        raise RuntimeError('Smoke optimization did not reduce loss')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {'config': args.config, 'seed': 42, 'torch': torch.__version__,
              'depth_comparison': results, 'initial_gradient_norms': gradient_norms,
              'smoke_loss': history, 'note': 'Fixed-noise smoke test, not a trained production generator.'}
    (output / f'{args.config}_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, _) in enumerate(cases.items()):
        axes[0].plot([2, 3, 4], [results[str(d)][name] for d in (2, 3, 4)], 'o-', label=name)
    axes[0].set(xlabel='Truncation depth', ylabel='Sig-W1 (raw L2)', xticks=[2, 3, 4])
    axes[0].legend()
    axes[1].plot(history)
    axes[1].set(xlabel='Optimization step (fixed noise)', ylabel='Sig-W1', title='Small LSTM gradient smoke test')
    fig.tight_layout()
    fig.savefig(output / f'{args.config}_validation.png', dpi=160)
    plt.close(fig)
    print(json.dumps({'config': args.config, 'depth_comparison': results,
                      'initial_loss': history[0], 'final_loss': history[-1]}, indent=2))


if __name__ == '__main__':
    main()
