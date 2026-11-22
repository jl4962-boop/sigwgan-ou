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
