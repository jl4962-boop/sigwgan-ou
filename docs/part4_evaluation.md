# Part 4 Test evaluation and final results

The frozen LSTM generators reproduce the main OU setting reasonably well, but retain a small persistence bias. On the slow setting, marginal shape and temporal dependence both show errors on held-out test data. The validation description “memory right” does not fully carry over to this test evaluation. This section reports completed test evaluation; the default-loss test ablation has a runner but has **not been executed**.

## Evaluation protocol

Source snapshot: `baa5efd3d5bbbe3801b7c05801cfed70bd0573c9`. We evaluate the six existing validation-selected `best.pt` checkpoints, three training seeds for each setting. We do not choose a new checkpoint using test results. Dataset generation on CPU reproduces all six original split hashes; train/validation hashes are additionally checked against the saved training histories. The test hashes and full model SHA-256 hashes are recorded in [the protocol](../results/part4/protocol.json) and [test reference metadata](../results/part4/test_reference.json).

Each model supplies 10,000 paths for each of three **new sampling seeds**, compared with the fixed 2,000-path test split. Sampling repeats are first averaged within training seed; the table then reports the mean and sample standard deviation across the three training-seed means. Sampling repeats are not counted as additional trained models. The AR(1) baseline is fitted only on the 10,000 training paths. Its reported spread, and that of the independent exact-OU control, describes three sampling draws, not training variability. These standard deviations are not confidence intervals, and all comparisons share a test reference.

For each metric, the noise-floor denominator is the average of five independent exact-OU batches of 10,000 paths compared with that same test split. These batches are separate from the exact-OU control draws. This matches sample sizes and avoids reusing the training sample as the only floor reference. The denominator remains a finite-sample estimate conditional on one test set. A ratio below one is not evidence of superiority to the true law; fitted AR(1) need not achieve exactly one either.

## Held-out test results

| Setting | Model | Marginal W1 / floor | Correlation MAE / floor | Implied theta | Var at t=0 |
|---|---|---:|---:|---:|---:|
| main | LSTM tuned | 1.262 ± 0.227 | 0.615 ± 0.101 | 0.955 ± 0.015 | 0.126 ± 0.003 |
| main | Fitted AR(1) | 0.938 ± 0.063 | 0.602 ± 0.025 | 0.973 ± 0.004 | 0.127 ± 0.001 |
| main | Exact OU control | 0.964 ± 0.079 | 0.749 ± 0.238 | 1.000 ± 0.012 | 0.126 ± 0.001 |
| slow | LSTM tuned | 5.126 ± 2.601 | 3.063 ± 1.343 | 0.126 ± 0.068 | 0.534 ± 0.017 |
| slow | Fitted AR(1) | 1.233 ± 0.204 | 1.788 ± 0.579 | 0.191 ± 0.008 | 0.649 ± 0.003 |
| slow | Exact OU control | 0.947 ± 0.101 | 0.948 ± 0.337 | 0.197 ± 0.006 | 0.625 ± 0.006 |

Main has marginal W1 around 1.26 times the estimated floor and correlation error around 0.61 times the floor. It should be described as **close to the sampling scale with residual discrepancies**, rather than asserting every property was learned. The implied theta averages 0.955 against true theta 1, consistent with slightly excessive persistence. AR(1) has a lower main marginal discrepancy in this evaluation.

Slow has marginal W1 around 5.13 times the floor and correlation error around 3.06 times the floor, with considerable variation between training seeds. The implied theta averages 0.126 against true theta 0.2. Initial variance averages 0.534 against theoretical 0.625 (about 14.6 percent low); the held-out empirical initial variance is approximately 0.602. The old validation reference of 0.671 must not be reused as the test reference.

| Setting | Training seed | W1 / floor | Corr / floor | Implied theta | Var at t=0 |
|---|---:|---:|---:|---:|---:|
| main | 0 | 1.444 | 0.538 | 0.938 | 0.130 |
| main | 1 | 1.334 | 0.729 | 0.966 | 0.124 |
| main | 2 | 1.007 | 0.576 | 0.960 | 0.124 |
| slow | 0 | 8.129 | 4.262 | 0.141 | 0.554 |
| slow | 1 | 3.701 | 1.612 | 0.185 | 0.524 |
| slow | 2 | 3.549 | 3.313 | 0.052 | 0.524 |

The slow histogram for seed 0 contains a central spike and additional clusters at later times. This is direct evidence of an incorrect marginal shape. The correlation-difference heatmap and implied parameters show temporal discrepancies as well. ACF curves can appear visually close when correlations are near one, so raw metric values and noise-normalised errors should accompany the plot. Seed 0 is a fixed illustration, not a newly selected representative; the table includes all seeds.

![Test model comparison](../figures/part4/test_model_comparison.png)

![Main test diagnostics](../figures/part4/main_test_diagnostics.png)

![Slow test diagnostics](../figures/part4/slow_test_diagnostics.png)

## Depth five signature diagnostics

All Part 4 signature evaluations use **depth 5**, original value units, and the same feature map for every model. We report two distinct definitions:

1. `sigw1_d5_raw_full`: the L2 norm of the difference of mean signatures of the entire time-augmented, zero-basepoint path, levels 1 through 5, without factorial weights.
2. `sigw1_d5_factorial_dyadic3`: the **sum of window-level L2 norms**, with level k coordinates multiplied by k factorial, over the existing Part 3 dyadic windows at levels 0 through 3. Time is re-scaled to [0,1] in each window; the basepoint is added only to windows starting at the original initial point. Value scale is one. This matches the tuned objective's feature conventions; it is not a single norm after concatenating windows.

Feature expectations are estimated in float64 and accumulated in chunks before taking the norm. The depth-3 metric in old training histories is retained as historical validation metadata; no training code or past checkpoint selection rule was changed.

| Setting | Model | Raw full-path depth-5 / floor | Factorial dyadic depth-5 / floor |
|---|---|---:|---:|
| main | tuned | 0.881 ± 0.313 | 0.980 ± 0.176 |
| main | ar1 | 0.955 ± 0.142 | 1.047 ± 0.123 |
| main | exact_ou | 0.800 ± 0.227 | 0.950 ± 0.146 |
| slow | tuned | 4.001 ± 1.605 | 1.599 ± 0.432 |
| slow | ar1 | 1.637 ± 0.541 | 1.551 ± 0.205 |
| slow | exact_ou | 0.948 ± 0.201 | 1.029 ± 0.115 |

Slow's weighted signature ratio is about 1.60 despite much larger marginal and correlation errors. This supports evaluating additional properties rather than interpreting a small finite-feature discrepancy as equality of path laws. It does not by itself prove which modelling or optimisation mechanism caused failure.

## Parameter calibration and assumptions

We generated 100 independent exact-OU batches per setting, each containing 10,000 paths, and applied the same pooled AR(1) fit. The empirical standard deviations of implied theta were 0.01500 for main and 0.00773 for slow. This provides context for parameter-estimation noise under the true OU law. It is not a formal p-value for a non-Gaussian trained generator. Invalid OU fits are recorded as JSON null with a validity flag rather than silently clipping a coefficient.

The theoretical reference assumes constant OU parameters, positive theta and sigma, stationary Gaussian initial values independent of future Brownian increments, and exact Gaussian grid transitions. The grid is T=1 and dt=0.02. Stationary variance is sigma squared divided by 2 theta, and stationary ACF is exp(-theta times lag). Changing theta at fixed sigma changes both memory and variance. Main and slow's original datasets share random numbers, so their statistics must not be pooled as independent datasets.

## Computational cost

The following original training times come from Part 3 logs. They exclude validation overhead, and some runs shared the GPU, so they are descriptive rather than controlled timing comparisons.

| Setting | Seed | Original training device | Logged training seconds excluding validation |
|---|---:|---|---:|
| main | 0 | NVIDIA L4 | 882.5 |
| main | 1 | NVIDIA L4 | 524.6 |
| main | 2 | NVIDIA L4 | 524.8 |
| slow | 0 | NVIDIA L4 | 219.0 |
| slow | 1 | NVIDIA L4 | 219.1 |
| slow | 2 | NVIDIA L4 | 219.0 |

New CPU sampling benchmarks use 4 threads, two warmups, seven timed repeats and 2,000 paths per call, excluding checkpoint loading and metric computation. They include random-noise generation and output allocation. Timings depend on the shared host and must not be compared directly with GPU training or sampling times.

| Setting | Model | Median seconds to sample 2000 paths |
|---|---|---:|
| main | tuned seed 0 | 0.08697 |
| main | tuned seed 1 | 0.09604 |
| main | tuned seed 2 | 0.08843 |
| main | ar1 | 0.00346 |
| main | exact_ou | 0.00319 |
| slow | tuned seed 0 | 0.08961 |
| slow | tuned seed 1 | 0.08372 |
| slow | tuned seed 2 | 0.08266 |
| slow | ar1 | 0.00319 |
| slow | exact_ou | 0.00337 |

## Ablation status and remaining work

The old stage-one default-loss runs retain logs but no checkpoints. Therefore those validation numbers cannot be relabelled as test results. The new `scripts.train_part4_ablation` runner pairs each control with the corresponding committed model's seed, generator, batch size, learning-rate schedule, steps and validation-only selection rule, changing only the **combined objective settings** to depth 3, no factorial weights and no dyadic windows. This default-loss training condition is intentionally depth 3; **evaluation of both conditions remains depth 5**.

The complete six-run control training was not executed in this CPU-only session. A measured CPU benchmark required about 30.6 seconds of training-loop time for ten large-batch steps with two threads, so a full matched comparison would require hours. No unmeasured ablation numbers or causal claims are included. CPU versus the original GPU execution would also be an implementation difference to disclose; matching hardware is preferable. This leaves the requested test-set ablation pending, rather than claiming the entire experimental plan is complete.

To run the remaining controls on a GPU without opening the test split:

```bash
python -m scripts.train_part4_ablation --device cuda
python -m scripts.evaluate_generator --include-ablation --out results/part4_with_ablation
python -m scripts.plot_part4 --results results/part4_with_ablation --out figures/part4_with_ablation
```

The evaluation specification and configurations must stay fixed after the test set has been inspected. The trained controls are selected on validation data only. The combined comparison cannot establish the individual effect of depth, weighting or windows. Logsig-RNN is outside the current LSTM evaluation scope and has not been implemented.

## Reproduction and outputs

```bash
python -m scripts.generate_ou_data
python -m scripts.generate_ou_data --check
python -m pytest -q
python -m scripts.evaluate_generator --out results/part4_reproduced --threads 4
python -m scripts.benchmark_part4 --out results/part4_reproduced/sampling_benchmark.json
python -m scripts.plot_part4 --results results/part4_reproduced --out figures/part4_reproduced
```

Use a new output directory: the evaluator refuses to overwrite an existing run. Runtime versions are recorded in protocol.json; this run used Python 3.12.16 and torch 2.15.0+cpu on CPU. Numerical results can vary slightly with runtime and hardware. The source repository's pinned requirements target a different Python/runtime; the current runtime already provided plotting/numerical dependencies, with CPU torch and pytest installed separately.

- `records.csv/json`: all 30 model/sampling evaluations and raw values.
- `summary.csv/json`: nested summaries, preserving the distinction between seed and sampling variability.
- `noise_floors.json`: all five floor draws per setting and their spread.
- `calibration.json`: exact-OU parameter sampling calibration.
- `protocol.json`, `test_reference.json`, `complete.json`: configurations, checksums, reference metadata and successful completion marker for the requested evaluation jobs; this marker does not imply ablation completion.
- `sampling_benchmark.json`: individual measured durations and timing protocol.
- `*_plot_data.npz`: fixed illustrative paths and summaries; plotting does not resample or select checkpoints.

Numerical tests cover agreement with the existing depth-5 objective (including all dyadic windows), chunk-size invariance, unequal-sample W1, correlation's scale blindness, undefined floors, incompatible OU fits and aggregation without pseudoreplication. AI assistance was used for implementing and reviewing Part 4; all reported test numbers were produced by the committed evaluation code.
