# sigwgan-ou
Learning Ornstein-Uhlenbeck path distributions using an LSTM generator and Signature-Wasserstein loss in PyTorch.

## Repository layout

```
sigwgan_ou/
  data/        Part 1: exact OU simulation, closed-form moments, empirical stats, dataset I/O
  baselines/   Part 1: AR(1) parametric OU baseline
  signatures/  Part 2: differentiable signatures and the Sig-Wasserstein loss
  models/      Part 3: LSTM generator
  training/    Part 3: training objective, validation monitor, trainer, checkpoints
scripts/       command-line entry points (run from the repo root with python -m scripts.<name>)
tests/         pytest suite
docs/          design notes and report drafts
figures/       figures used in the report
data/          generated datasets (git-ignored; reproduce with the scripts below)
models/        Part 3: trained generator checkpoints
results/       Part 3: tuning tables
notebooks/     Colab runner for Part 3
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

## Part 3: LSTM generator and Sig-W1 training

```bash
python -m scripts.train_generator --config main --out results/part3/runs/main_s0      # one run
python -m scripts.tune_generator --config main --stage all                            # tuning + final seeds
python -m scripts.plot_part3                                                          # figures/part3/
python -m scripts.sample_generator --checkpoint models/part3/main/seed0/best.pt \
    --n 2000 --out data/part3/main/seed0_best_samples.pt                              # paths for Part 4
bash scripts/run_part3_colab.sh setup|sweep|plots                                     # whole pipeline on a GPU
```

```python
from sigwgan_ou.training import load_generator
model, ckpt = load_generator("models/part3/main/seed0/best.pt")
fake = model.sample(2000, seed=2026)    # float32, (2000, 51, 1), same layout as test.pt
```

Result on the validation split: on `main` the generator matches the marginals and the correlation
structure to within sampling noise (3 seeds); on `slow` the correlation structure is right but the
marginals are not (see section 8 of the hand-off).

LSTM generator (`sigwgan_ou/models/`), training objective built on the Part 2 loss,
validation monitor, trainer and checkpoints (`sigwgan_ou/training/`). Design, tuning
results, trained models and limitations: **[docs/part3_lstm_training.md](docs/part3_lstm_training.md)**.
Colab runner: `notebooks/part3_colab.ipynb`. Figures go to `figures/part3/`.


## Part 4: held-out test evaluation

```bash
python -m scripts.evaluate_generator --out results/part4_reproduced --threads 4
python -m scripts.benchmark_part4 --out results/part4_reproduced/sampling_benchmark.json
python -m scripts.plot_part4 --results results/part4_reproduced --out figures/part4_reproduced
```

Six frozen validation-selected models are evaluated on test data with fresh sampling
seeds, a training-only fitted AR(1) baseline and independent exact-OU controls.
**All test signature diagnostics use depth 5**: raw full-path and factorial-weighted
level-3 dyadic-window distances are reported separately. Historical Part 3
validation diagnostics/checkpoint selection are unchanged. Results are in
`results/part4/`, figures in `figures/part4/`, and methods/results/limitations in
[the English report](docs/part4_evaluation.md) and
[中文讲解](docs/part4_evaluation_zh.md).

The full matched **default-loss test ablation is not yet run**. Its reproducible
training runner is `python -m scripts.train_part4_ablation --device cuda`; after
training, evaluate with `--include-ablation` and a fresh output directory.
