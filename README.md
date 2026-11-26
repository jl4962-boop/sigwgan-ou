# sigwgan-ou
Learning Ornstein-Uhlenbeck path distributions using an LSTM generator and Signature-Wasserstein loss in PyTorch.

## Repository layout

```
sigwgan_ou/
  data/        Part 1: exact OU simulation, closed-form moments, empirical stats, dataset I/O
  baselines/   Part 1: AR(1) parametric OU baseline
scripts/       command-line entry points (run from the repo root with python -m scripts.<name>)
tests/         pytest suite
docs/          design notes and report drafts
figures/       figures used in the report
data/          generated datasets (git-ignored; reproduce with the scripts below)
```

## Part 1: OU data

```bash
pip install -r requirements.txt
python -m scripts.generate_ou_data      # data/ou/{main,slow}/{train,val,test}.pt
python -m scripts.fit_ar1_baseline      # AR(1) baseline fit + samples
python -m scripts.plot_ou_validation    # figures/part1/
python -m pytest
```

```python
from sigwgan_ou.data import load_split
train = load_split("main", "train")     # float32, (10000, 51, 1)
```

Interface, design decisions and hand-off notes: **[docs/part1_ou_data.md](docs/part1_ou_data.md)**.
Report drafts: [docs/report_ou_zh.md](docs/report_ou_zh.md), [docs/report_ou_en.md](docs/report_ou_en.md).

## Part 2: differentiable signatures and loss

```bash
python -m pytest -q
python -m scripts.validate_signatures --config main
python -m scripts.validate_signatures --config slow
```

```python
from sigwgan_ou.data import load_split
from sigwgan_ou.signatures import SigWassersteinLoss
criterion = SigWassersteinLoss(load_split("main", "train"), depth=3)
# loss = criterion(generator(noise))  # output shape (batch, 51, 1)
# loss.backward()
```

Pure PyTorch implementation of paper Eq. (7), with time and basepoint augmentation.
See [Part 2 hand-off](docs/part2_signature_loss.md) for preprocessing, verification,
integration, and limitations. Diagnostics go to `figures/part2/`.
