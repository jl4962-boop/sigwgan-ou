# Part 3: LSTM generator and Sig-W1 training (hand-off)

> Readers: the Part 4 owner (evaluation) and whoever writes the method/experiment sections of the report.
> After reading this you should be able to load a trained generator, draw paths from it, retrain or
> re-tune it, and know which choices were made, why, and what the alternatives were.


---

## 0. Quick start

```bash
# repository root, data from Part 1 (python -m scripts.generate_ou_data)
python -m scripts.train_generator --config main --out results/part3/runs/main_s0          # one run, tuned defaults
python -m scripts.tune_generator --config main --stage all                                # tuning + 3 final seeds
python -m scripts.summarize_runs models/part3/*/seed*/history.json --full                 # table of runs
python -m scripts.plot_part3                                                              # figures/part3/
python -m scripts.sample_generator --checkpoint models/part3/main/seed0/best.pt \
    --n 2000 --seed 2026 --out data/part3/main/seed0_best_samples.pt                      # input for Part 4
bash scripts/run_part3_colab.sh setup|sweep|plots                                         # whole pipeline (GPU)
python -m pytest                                                                          # 160 passed, 5 skipped
```

```python
from sigwgan_ou.training import load_generator
model, ckpt = load_generator("models/part3/main/seed0/best.pt")     # CPU by default
fake = model.sample(2000, seed=2026)          # torch.float32, (2000, 51, 1): same layout as data/ou/main/test.pt
ckpt["train_config"]                          # every hyperparameter of the run
ckpt["val_metrics"]                           # validation metrics of this checkpoint
```

A GPU is not required to *use* the models (sampling 2000 paths takes 3-7 ms on the L4 and about 0.09 s on
a CPU with `scripts.sample_generator`), only to re-run training and tuning in reasonable time. `TrainConfig` / `train_generator` defaults
are the configuration selected in section 8 (depth 5, k!-normalised, dyadic windows q = 3, i.i.d. noise,
batch 8192, 3000 steps); the final slow models used batch 2048 (`--batch-size 2048`).

---

## 1. What Part 3 delivers

| File | Content |
|---|---|
| `sigwgan_ou/models/lstm.py` | `LSTMGenerator`, `GeneratorConfig`: noise `(B, 51, d)` -> paths `(B, 51, 1)` |
| `sigwgan_ou/training/objective.py` | `SigWObjective`: training loss built from the Part 2 loss; `fast_signature`; `dyadic_windows` |
| `sigwgan_ou/training/metrics.py` | `ValidationMonitor`: validation metrics, noise floors and the selection score |
| `sigwgan_ou/training/trainer.py` | `TrainConfig`, `train`, `save_checkpoint`, `load_generator` |
| `scripts/train_generator.py` | one training run from the command line |
| `scripts/tune_generator.py` | the two tuning stages and the final 3-seed training |
| `scripts/sample_generator.py` | draw paths from a checkpoint and save them as a `.pt` tensor |
| `scripts/summarize_runs.py` | compact table of finished runs |
| `scripts/plot_part3.py` | `figures/part3/` |
| `scripts/run_part3_colab.sh`, `notebooks/part3_colab.ipynb` | the whole pipeline on a Colab GPU |
| `tests/test_generator.py`, `test_objective.py`, `test_training.py` | 110 new tests (5 oversized parameter combinations skipped) |
| `models/part3/<config>/seed<k>/` | final checkpoints (`best.pt`) and training logs (`history.json`) |
| `results/part3/sweeps/<config>/` | tuning tables (`*_runs.csv`, `*_summary.csv`, `*_selected.json`) and the training history of every tuning run (`all_histories.json`) |
| `results/part3/followups/slow_followups.json` | histories of the follow-up checks on slow (section 8.3) |
| `figures/part3/` | training curves, tuning summaries, validation sanity checks |

Nothing in Parts 1 and 2 was modified. Part 3 only imports them.

---

## 2. Starting point: checks on Parts 1 and 2

Before building on them I re-ran both parts on the machine used for training (Colab, NVIDIA L4,
Python 3.13, torch 2.14.1):

* **Data.** `python -m scripts.generate_ou_data` reproduces all six splits bit for bit: every SHA-256
  matches the table in the Part 1 hand-off (`run_part3_colab.sh setup` checks this automatically).
* **Tests.** The full suite passes, including the Part 1 CUDA test that is skipped on CPU machines:
  160 passed, 5 skipped: the 55 tests of Parts 1-2 (CUDA test included) and 105 of the 110 Part 3 tests
  (the 5 skips are oversized parameter combinations of one Part 3 test).
* **Loss interface.** The Part 2 contract is used exactly as documented in its hand-off: the loss
  receives raw paths `(batch, 51, 1)` in float32, adds the time channel and the zero basepoint itself,
  and its target is fitted on the training split only. A test checks that the Part 3 objective with
  default options returns *the same value and the same gradient* as `SigWassersteinLoss.forward`.
* **The Part 2 hand-off asks the generator to produce a random initial value** (the data start from the
  stationary law). The generator below does this; section 5 shows that the loss itself barely checks it,
  which turned out to be the most important finding of this part.

---

## 3. Generator

`LSTMGenerator` follows the authors' `LSTMGenerator` (official repository
[SigCGANs/Sig-Wasserstein-GANs](https://github.com/SigCGANs/Sig-Wasserstein-GANs),
`lib/networks/generators.py`, configs `configs/*/generator/LSTM.json`), with one change forced by our data
(the random initial state) and one choice made by the tuning (the noise input).

| | authors | ours |
|---|---|---|
| layers / hidden size / noise dimension | 2 / 50 / 5 | 2 / 50 / 5 (defaults, `GeneratorConfig`) |
| LSTM input | random walk `cumsum(0.1 * N(0, 1))`, first point 0 | tuned: i.i.d. `N(0, 1)` per step (`noise_type="iid"`) or the authors' random walk (`"brownian"`) |
| initial state | `h0 = 0` (`init_fixed=True`) in all their configs | `h0 = tanh(MLP(z_0))`, `c0 = 0` (their `init_fixed=False` option) |
| read-out | linear, no bias | linear with bias |
| output | path values at the 51 grid points | same, float32, shape `(B, 51, 1)` |

*Why the random initial state.* With `h0 = 0` and the random-walk input (whose first point is 0) the
first output is the same number for every path, so the generator could never reproduce
`X_0 ~ N(mu, sigma^2/(2 theta))`. Drawing `h0` from a small network of the first noise vector makes
`X_0` random under both noise types. Size: 39,801 trainable parameters (LSTM 31,800, initial-state
network 7,950, read-out 51).

The whole noise tensor is drawn as standard normal `(B, 51, noise_dim)`; `generator(noise)` is a
deterministic function of it, so the Part 2 contract `loss = criterion(generator(noise))` holds as is.
`model.sample(n, seed=...)` draws noise with a dedicated, seeded `torch.Generator` and works on any device.

---

## 4. Training procedure

### 4.1 Loop

Exactly the authors' `SigWGANTrainer` loop (`lib/trainers/sig_wgan.py`), which is what turns the GAN
min-max problem into plain minimisation (paper section 4.1, Eq. 7): no discriminator; at every step a
fresh noise batch -> generator -> Sig-W1 distance to the fixed expected signature of the training set ->
backward -> Adam step. Learning-rate schedule as in the authors' code: StepLR, x0.95 every 128 steps.

```text
for step in 1..n_steps:
    x_fake = G(noise ~ N(0, I))                  # (B, 51, 1)
    loss   = sum_windows || w * (mean_i S(x_fake_i) - E_train S(X)) ||_2     # Eq. (7), section 4.2
    Adam step, lr <- lr * 0.95 every 128 steps
    every 100 steps: validation metrics on 10,000 generated paths (fixed noise); keep the best checkpoint
```

### 4.2 Objective (`SigWObjective`)

With its default arguments `SigWObjective` *is* the Part 2 loss (time + zero-basepoint augmentation,
depth 3, L2 norm of the difference of mean signatures). Four options were added on top of it, all off by
default in `SigWObjective` (the trainer's `TrainConfig` defaults switch on the two that were selected);
the first, second and fourth are taken from the authors' code:

* **`normalise=True`** multiplies the level-k signature terms by k! before the norm (the authors'
  `normalise_sig`). Raw level-k terms are of order |path|^k / k!, so without it the levels above 3 are
  numerically almost invisible in the L2 norm.
* **`dyadic_levels=q`** adds the Sig-W1 distances of all dyadic sub-windows of levels 0..q (the authors'
  `SigWGANTrainerDyadicWindows`): level j cuts the 51 points into 2^j consecutive windows (each later
  window re-uses the last point of the previous one), every window is time-augmented on its own [0, 1]
  grid, and only the windows that start at t = 0 get the basepoint. q = 3 gives 1 + 2 + 4 + 8 = 15
  windows (the shortest have 6 points). Each window's target is fitted on the training split.
* **`estimator="unbiased"`** replaces the plug-in batch value by the U-statistic of its square. The plug-in
  value has E||mean_B S - t||^2 = ||E S - t||^2 + tr Cov[S]/B; the second term depends on the generator and
  pulls towards too-small signature variance. The U-statistic removes that bias (tested). It is kept as an
  option but was not tuned: with the batch sizes finally used (2048-8192) the bias term is small, and the
  probe runs gave no sign that it mattered.
* **`value_scale=c`** (`TrainConfig.value_std`: c = value_std / std of the training split) multiplies the
  path values by c inside the loss only - the authors' `Scale` augmentation. Level-k terms scale like c^k,
  so c changes how much the k!-weighted high levels weigh. Tested on slow (section 8.3), not adopted.

*Speed.* Part 2's `signature` adds the 51 segments one at a time (Chen's identity). `fast_signature`
computes the same signature by combining segments pairwise in a balanced tree (~6 rounds), and the dyadic
windows are padded (by repeating their last point, which adds zero increments and leaves the signature
unchanged) and batched into one call per window-length class. Agreement with Part 2 is tested to 1e-12 in
float64, for values and gradients. Measured on the L4 (depth 3, batch 1024, 300 steps): 4.1 s with the fast
version vs 23.3 s with Part 2's sequential version, with the same validation metrics up to floating-point
rounding.

### 4.3 Validation monitor and checkpoint selection

Every 100 steps the generator draws 10,000 paths from a fixed noise seed, and `ValidationMonitor` compares
them with the **validation** split (test is never touched in Part 3):

| metric | definition | why |
|---|---|---|
| `marginal_w1` | exact 1-D W1 between real and generated marginals at each of the 51 times, averaged | paper's marginal-distribution metric; proposal metric 1 |
| `corr_mae` | mean |corr_real(s,t) - corr_fake(s,t)| over the off-diagonal pairs of the 51 x 51 correlation matrix | paper's correlation metric (averaged instead of summed); proposal metric 2 |
| `cov_mae`, `sigw1_val_d3` | covariance-matrix MAE; Part 2 Sig-W1 (depth 3) to the validation mean signature | diagnostics, comparable across objectives |
| `var_t0`, `var_avg`, `acf_lag1`, `ar1_theta` | variance at t = 0, average variance, lag-1 ACF, theta implied by the Part 1 AR(1) fit | diagnostics with an OU meaning |

All metrics are non-zero even for a perfect generator. Each is therefore divided by its **noise floor**:
the same metric computed between the training set (10,000 real paths, the same size as the generated
sample) and the validation set. A ratio near 1 means "as close to the validation data as an independent
real sample of the same size". The **selection score** is

    score = 0.5 * (marginal_w1 / floor + corr_mae / floor)

and the checkpoint with the lowest score is saved as `best.pt` (the last one as `final.pt`). The authors
select on the covariance error against their test data; we select on validation data only. Because the
best of ~20-30 evaluations is kept, the validation score of `best.pt` is optimistically biased; the
unbiased numbers are Part 4's test-set evaluation.

Floors measured on our data: main `marginal_w1` 0.0116, `corr_mae` 0.0075; slow 0.0224 and 0.0023.

### 4.4 Reproducibility

`torch.manual_seed(seed)` before the model is built; the training noise and the evaluation noise come from
their own seeded `torch.Generator`s. On CPU two runs with the same seed give identical histories (tested).
On CUDA, cuDNN's LSTM kernels are not bit-wise deterministic, so repeated GPU runs agree only up to small
numerical differences; the seed-to-seed spread (three final seeds) is the relevant variability.
Every checkpoint stores the full `TrainConfig`, the data SHA-256s and the torch version.

---

## 5. What the first runs showed (and why the objective has the extra options)

All runs in this section: 3000 steps, seed 0, run with
`python -m scripts.train_generator --config <cfg> --batch-size <B> --depth <d> [--normalise] [--estimator unbiased] [--dyadic-levels q]`.
Scores are best-checkpoint validation scores (1 = noise floor). The runs were exploratory and their files
were not kept; the tuning in section 8 covers the same settings systematically.

| data | objective | B | score | W1 ratio | corr ratio | var(X_0) | implied theta |
|---|---|---:|---:|---:|---:|---:|---:|
| main | Part 2 default (depth 3, raw), authors' batch | 1024 | 8.93 | 9.28 | 8.58 | **0.013** | 0.53 |
| main | depth 3, raw | 8192 | 7.31 | 9.40 | 5.22 | 0.127 | 0.97 |
| main | depth 4, k!, unbiased | 1024 | 4.80 | 8.44 | 1.16 | 0.066 | 0.75 |
| main | depth 4, k!, unbiased | 8192 | 4.51 | 7.84 | 1.17 | 0.057 | 0.69 |
| main | depth 5, k! | 8192 | 1.14 | 1.21 | 1.06 | 0.187 | 1.17 |
| slow | Part 2 default | 1024 | 22.46 | 21.02 | 23.91 | **0.003** | 2.69 |
| slow | depth 4, k!, unbiased | 8192 | 27.92 | 13.46 | 42.37 | **0.000** | 0.36 |
| slow | depth 5, k! (800 steps) | 8192 | 25.72 | 12.23 | 39.21 | **0.003** | 0.90 |
| slow | depth 5, k!, dyadic q = 3 (800 steps) | 8192 | 4.89 | 8.24 | 1.53 | 0.607 | 0.16 |

Validation values for reference: main var(X_0) = 0.134, implied theta 0.98; slow var(X_0) = 0.671, implied theta 0.194.

Three lessons:

1. **The full-path signature hardly sees the initial value.** In most runs the generator learned to start
   every path near 0 and to jump to the right level within the first step (var(X_0) ~ 0 while the
   variance from t = 0.02 on is correct). With time running over [0, 1], "X_0 random" and "X_0 = 0 followed
   by a jump during [0, 0.02]" differ only in signature terms weighted by the 0.02-long time interval, so
   the Sig-W1 distance between them is tiny: the metric, not the optimiser, allows this. On `slow`, where
   X_0 carries most of the variance of the whole path, this ruins the correlation structure (corr ratio
   24-42). The dyadic windows fix it: in the first level-3 window (6 points, re-scaled to [0, 1]) the first
   step lasts 1/5 of the time and the jump is heavily penalised (var(X_0) 0.607 vs 0.671, corr ratio 1.5).
2. **Depth 3 does not pin down the marginal shape.** Depth-3 expected signatures constrain only moments up
   to order 3; the LSTM produced marginals with the right mean and variance but the wrong shape (W1 ratio
   ~9 with var_avg correct). k!-normalised depth 5 brought the main W1 ratio to 1.2. An offline check with a
   NumPy port of the Part 2 signature agrees: for OU paths with theta = 0.7 instead of 1, the raw distance
   in units of its sampling noise is 2.1 / 2.2 / 2.3 at depth 3 / 4 / 5, i.e. raw higher levels add almost
   nothing, while with k! weights it is 3.1 / 3.5 / 3.4.
3. **Batch noise.** With B = 1024 the batch Sig-W1 plateaued at about 0.019-0.020, which is the noise floor of
   a 1024-path batch (sqrt(tr Cov[S] / B) ~ 0.019 for depth 3): the gradient signal for the remaining
   errors is buried in batch noise. Larger batches are cheap on a GPU, hence B in {2048, 8192} below.

These are properties of the loss as configured in Part 2 (depth 3, time + basepoint, full path), not bugs
in it; Part 2's own hand-off already notes that depth 2 is blind to time order and that the loss value alone
is not a quality measure. **Part 3 does not change the Part 2 module**; it uses the authors' two options
(normalisation, dyadic windows) on top of it, selected on validation data. How the report presents
them relative to the Part 2 default is discussed in section 10.

---

## 6. Tuning design

Two stages, each selected on validation data with the score of section 4.3 (mean over seeds 0 and 1 of the
best score), 2000 steps per run; then the final configuration is retrained for 3000 steps with seeds 0, 1, 2.
Main and slow are tuned separately.

| stage | grid | fixed |
|---|---|---|
| 1. objective | {depth 3 raw (Part 2 default), depth 3 k!, depth 4 k!, depth 5 k!} x dyadic levels {0, 3} | iid noise, B = 8192, lr 1e-3, plug-in |
| 2. generator | noise input {iid, brownian} x batch size {2048, 8192} | stage-1 objective, lr 1e-3 (authors' value) |
| final | stage-2 configuration, seeds 0, 1, 2, 3000 steps | |

Raw depth 4/5 are omitted (lesson 2). The learning rate stays at the authors' 1e-3 with their schedule;
the unbiased estimator is not in the grid (section 4.2). All runs of all stages are listed with their
metrics in `results/part3/sweeps/<config>/{objective,generator,final}_runs.csv`; the means and standard
deviations over seeds are in `*_summary.csv`; the choice in `*_selected.json`; the full training history
of every tuning run in `all_histories.json` (keys `<stage>/<run>`).

---

## 7. Compute

Colab Pro+, NVIDIA L4 (24 GB), 12 vCPUs. main and slow tuned in parallel processes on the same GPU; the
whole pipeline (stages 1-2 and final training, 2 x 27 runs) took about 3 hours of wall-clock time.
Per-run training time without validation overhead is in every `history.json`
(`summary.train_time_s`), together with the time to sample 2000 paths (`sample_time_2000_s`, 3-7 ms on
the GPU). Single-process costs on the L4 at B = 8192, depth 5: ~74 ms per step for the full-path
objective and ~176 ms per step with dyadic windows (q = 3); with two processes sharing the GPU, a
2000-step tuning run took 190 s (depth 3, full path) to 775 s (depth 5, dyadic, B = 8192).

---

## 8. Results

All numbers are on the **validation** split (10,000 generated paths vs the 2,000 validation paths) and
come from `results/part3/sweeps/<config>/*.csv` and `models/part3/<config>/seed<k>/history.json`.
Score 1 = noise floor (an independent real sample of the same size); lower is better.

### 8.1 Stage 1 - objective (2 seeds each, 2000 steps, iid noise, B = 8192)

| objective | main score | main W1 / corr ratio | slow score | slow W1 / corr ratio |
|---|---:|---:|---:|---:|
| depth 3, raw, full path (**Part 2 default**) | 7.27 +- 0.09 | 9.66 / 4.89 | 27.62 +- 6.18 | 17.38 / 37.85 |
| depth 3, k!, full path | 7.77 +- 1.04 | 9.77 / 5.77 | 18.94 +- 10.00 | 14.88 / 23.00 |
| depth 4, k!, full path | 4.55 +- 0.07 | 8.15 / 0.96 | 18.18 +- 0.58 | 11.12 / 25.24 |
| depth 5, k!, full path | 1.24 +- 0.07 | 1.36 / 1.13 | 10.22 +- 1.28 | 7.62 / 12.82 |
| depth 3, raw, dyadic q = 3 | 4.19 +- 0.62 | 7.58 / 0.80 | 8.63 +- 0.70 | 15.05 / 2.22 |
| depth 3, k!, dyadic q = 3 | 3.58 +- 0.59 | 6.33 / 0.83 | 7.49 +- 0.13 | 13.42 / 1.56 |
| depth 4, k!, dyadic q = 3 | 3.22 +- 0.10 | 5.34 / 1.10 | 3.72 +- 1.20 | 5.42 / 2.03 |
| **depth 5, k!, dyadic q = 3** (selected for both) | **0.88 +- 0.00** | **0.98 / 0.79** | **3.48 +- 1.85** | **5.88 / 1.09** |

(+- = standard deviation over the two seeds.) The two effects of section 5 separate cleanly: the dyadic
windows fix the correlation structure (slow: corr ratio 13-38 without windows, 1.1-2.2 with them), and
depth 5 with k! weights fixes the marginal shape on main (W1 ratio 9.7 -> 1.0).

### 8.2 Stage 2 - generator (depth 5, k!, dyadic q = 3; 2 seeds, 2000 steps, lr 1e-3)

| noise input, batch | main score | slow score |
|---|---:|---:|
| iid, 8192 | **0.88 +- 0.00** (selected) | 3.48 +- 1.85 |
| iid, 2048 | 1.35 +- 0.03 | **3.06 +- 1.45** (selected) |
| brownian (authors' random walk), 8192 | 2.53 +- 0.59 | 3.81 +- 0.30 |
| brownian, 2048 | 2.97 +- 0.23 | 3.85 +- 0.24 |

i.i.d. noise beats the authors' random-walk input on both data sets. On main the larger batch is clearly
better; on slow the two batch sizes are within one standard deviation of each other, so the choice of
2048 there is not meaningful beyond "cheaper".

### 8.3 Final models (3 seeds, 3000 steps; validation metrics of `best.pt`)

| | main seed 0 | seed 1 | seed 2 | slow seed 0 | seed 1 | seed 2 | validation data |
|---|---:|---:|---:|---:|---:|---:|---|
| kept step | 2700 | 1900 | 2200 | 500 | 300 | 300 | |
| score | 0.84 | 0.89 | 0.93 | 4.08 | 2.04 | 2.05 | (1 = floor) |
| marginal W1 / floor | 0.84 | 0.95 | 0.76 | 6.81 | 2.99 | 3.05 | |
| correlation MAE / floor | 0.85 | 0.82 | 1.11 | 1.36 | 1.08 | 1.06 | |
| Sig-W1 (depth 3) / floor | 0.38 | 0.49 | 0.42 | 1.63 | 3.26 | 0.91 | |
| Var[X_0] | 0.126 | 0.125 | 0.124 | 0.557 | 0.526 | 0.529 | main 0.134, slow 0.671 (theory 0.125, 0.625) |
| average Var[X_t] | 0.128 | 0.126 | 0.125 | 0.608 | 0.570 | 0.681 | main 0.129, slow 0.660 |
| lag-1 ACF (dt = 0.02) | 0.9814 | 0.9812 | 0.9811 | 0.9965 | 0.9963 | 0.9966 | main 0.9808, slow 0.9962 (theory 0.9802, 0.9960) |
| implied theta (AR(1) fit) | 0.93 | 0.94 | 0.95 | 0.13 | 0.18 | 0.05 | main 0.98, slow 0.19 (true 1.0, 0.2) |
| training time (s) | 882* | 525 | 525 | 219 | 219 | 219 | |

\*seed 0 shared the GPU with the slow runs for longer. Sampling 2000 paths takes about 3 ms (main,
B = 8192 run) to 7 ms (slow) on the L4, i.e. negligible. Total tuning + final training: about 3 hours of
wall-clock time on one L4 (main and slow in parallel).

**main** is learned to within sampling noise: all three seeds are at the noise floor on both headline
metrics (ratios 0.76-1.11), the variance is flat at the stationary value, and the autocorrelation follows
exp(-theta h) (`figures/part3/main_val_check.png`). The implied theta (0.93-0.95) is slightly below the
true 1.0. The sampling standard deviation of this estimate from 10,000 paths is about 0.015 (Part 1
hand-off, section 7), so this is a small but real bias of the generator towards slightly stronger persistence.

**slow** is learned only partially. Temporal structure is right (correlation ratio 1.06-1.36, lag-1 ACF
matches), but the marginals are 3-7 times the floor and the variance is about 20 % too low at t = 0. The
generated paths cluster around a few levels instead of spreading like a Gaussian
(`figures/part3/slow_val_check.png`), and the curves in `figures/part3/slow_training_curves.png` show
why the kept checkpoints are so early: after about 300-500 steps the training loss keeps falling while
the marginal error grows. In other words, the optimiser finds non-Gaussian path laws whose truncated
(depth-5) expected signatures match the data better than the early, more Gaussian checkpoints - the
truncated signature does not pin down the marginal shape when, as here, almost all variation within the
window comes from the random level X_0 and the path barely moves. Two follow-up checks (2 seeds each,
2000 steps, batch 2048; not used for the final models; their training histories are in
`results/part3/followups/slow_followups.json`):

* *Value scaling* (`--value-std`, the authors' `Scale` augmentation, which changes how strongly the high
  levels weigh): std 0.35 -> scores 5.52 / 5.25 (depth 4: 7.63 / 8.70), std 1.0 -> 4.35 / 3.54,
  std 1.5 -> 5.19 / 4.62 (seeds 0 / 1), all worse than the native scale (std 0.8: 4.08 / 2.04).
  Scale is not the cause.
* *Depth 6* (k!, dyadic q = 3): scores 3.90 / 3.49, marginal W1 ratio 5.98 / 5.98. Var[X_0]
  (0.635) and the implied theta (0.21 / 0.18) come closer to the data, but the marginal error and the
  selection score do not improve on depth 5 (4.08 / 2.04, mean of the stage-2 runs 3.06) at twice the
  cost per step, so depth 5 was kept.

The slow result is therefore reported as a limitation of the method at our settings, not tuned away.
For scale: the AR(1) estimate of theta from 10,000 real slow paths has a sampling standard deviation of
only 0.0066 (Part 1 hand-off, section 7), so the generator's implied thetas (0.05-0.18 vs 0.19 on the
validation data) are real errors, not estimation noise - slow mean reversion over a window shorter than
its half-life is a weak signal, and the generator only partly picks it up.

---

## 9. Notes for Part 4

* Use `best.pt` of each seed (`models/part3/{main,slow}/seed{0,1,2}/best.pt`); sample with
  `scripts.sample_generator` (CPU, fixed seed) or `model.sample(n, seed=...)`. Samples have the layout of
  `test.pt`, so `sigwgan_ou.data.stats`, `fit_ar1` and the Part 1 `moment_checks` apply directly.
* The validation numbers in `history.json` were used for selection and are optimistic; report test-set
  numbers. Report the spread over the three seeds.
* The noise-floor idea (metric between two independent real samples of the same sizes) is a convenient way
  to make test-set numbers interpretable; the AR(1) baseline of Part 1 is the natural "known model class"
  reference.
* The paper also reports Sig-W1 itself; for comparability across our objectives use the Part 2 default
  (depth 3, full path) fitted on the test split, as `ValidationMonitor` does with validation data.
* Training and sampling times per run are in `history.json` (proposal: table of training and sampling times).
* Things worth looking at on the test split, given section 8.3: the marginal histograms of slow (clustering
  of levels), Var[X_0] on slow, and the implied theta on both data sets against the AR(1) baseline.
* The Part 2 default loss is the natural ablation: its stage-1 runs are `objective/d3_raw_q0_plugin_s{0,1}`
  in `results/part3/sweeps/<config>/all_histories.json` (training histories of every tuning run; the
  per-run checkpoints are not committed).

---

## 10. Design choices, alternatives and limitations

Main design choices, with the alternatives worth being ready to discuss in the presentation:

1. **Objective options beyond Part 2's default** (k! normalisation, dyadic windows). Both are in the authors'
   official code; section 5 shows why they were needed. Alternative: report the Part 2 default as the main
   result and these as an ablation.
2. **Selection score** = average of the marginal-W1 and correlation-MAE ratios (the two metrics of the
   proposal). Other weightings are possible; all raw metrics are logged, so a different rule can be
   applied to the existing runs without retraining.
3. **Batch size 2048-8192** instead of the authors' 1024 (section 5, lesson 3).
4. **Random initial hidden state** instead of the authors' fixed one (section 3) - required by our data.

Limitations:

* **slow is only partly learned** (section 8.3): correlations right, marginals 3-7x the noise floor,
  theta underestimated; the best checkpoints are early (300-500 steps). Value scaling and depth 6 did not
  fix it.
* Tuning is "basic": one stage at a time, two seeds per setting, 2000 steps per tuning run. Differences
  smaller than the seed-to-seed standard deviations in `*_summary.csv` should not be read as real.
* Validation scores of selected checkpoints are optimistically biased (best of many evaluations).
* Dyadic windows cost about 2.4x per step. The objective's cost grows like 2^depth.
* The LSTM is not the paper's Logsig-RNN; the project scope (professor-approved proposal) is the LSTM.
* Results are for two OU parameter sets on one grid (T = 1, dt = 0.02); no claims about other frequencies.

*AI disclosure:* AI (Claude) was used for reading and understanding the paper and the authors' code, and for coding.
