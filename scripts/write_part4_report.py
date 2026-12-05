"""Build the Part 4 English report and Chinese hand-off from saved numeric results."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results/part4')
    a=p.parse_args(argv);root=Path(a.results)
    if not (root/'complete.json').exists():raise ValueError('evaluation is incomplete')
    summary=json.loads((root/'summary.json').read_text())
    records=json.loads((root/'records.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text())
    calibration=json.loads((root/'calibration.json').read_text())
    floors=json.loads((root/'noise_floors.json').read_text())
    timing=json.loads((root/'sampling_benchmark.json').read_text())
    def stat(c,m,k):return next(r for r in summary if (r['config'],r['model'],r['metric'])==(c,m,k))
    def value(c,m,k,digits=3):
        r=stat(c,m,k);return f"{r['mean']:.{digits}f} ± {r['std']:.{digits}f}"
    table=['| Setting | Model | Marginal W1 / floor | Correlation MAE / floor | Implied theta | Var at t=0 |',
           '|---|---|---:|---:|---:|---:|']
    for c in ('main','slow'):
        for m,label in [('tuned','LSTM tuned'),('ar1','Fitted AR(1)'),('exact_ou','Exact OU control')]:
            table.append(f"| {c} | {label} | {value(c,m,'marginal_w1_ratio')} | {value(c,m,'corr_mae_ratio')} | {value(c,m,'ar1_theta')} | {value(c,m,'var_t0')} |")
    table='\n'.join(table)
    seedtable=['| Setting | Training seed | W1 / floor | Corr / floor | Implied theta | Var at t=0 |',
               '|---|---:|---:|---:|---:|---:|']
    for c in ('main','slow'):
        for seed in (0,1,2):
            rows=[r for r in records if r['config']==c and r['model']=='tuned' and r['train_seed']==seed]
            mean=lambda k:sum(r[k] for r in rows)/len(rows)
            seedtable.append(f"| {c} | {seed} | {mean('marginal_w1_ratio'):.3f} | {mean('corr_mae_ratio'):.3f} | {mean('ar1_theta'):.3f} | {mean('var_t0'):.3f} |")
    seedtable='\n'.join(seedtable)
    sigtable=['| Setting | Model | Raw full-path depth-5 / floor | Factorial dyadic depth-5 / floor |',
              '|---|---|---:|---:|']
    for c in ('main','slow'):
        for m in ('tuned','ar1','exact_ou'):
            sigtable.append(f"| {c} | {m} | {value(c,m,'sigw1_d5_raw_full_ratio')} | {value(c,m,'sigw1_d5_factorial_dyadic3_ratio')} |")
    sigtable='\n'.join(sigtable)
    cost=['| Setting | Model | Median seconds to sample 2000 paths |','|---|---|---:|']
    for r in timing['runs']:
        label=r['model']+(f" seed {r['train_seed']}" if r['train_seed'] is not None else '')
        cost.append(f"| {r['config']} | {label} | {r['median_seconds']:.5f} |")
    training=['| Setting | Seed | Original training device | Logged training seconds excluding validation |',
              '|---|---:|---|---:|']
    for r in protocol['checkpoints']:
        training.append(f"| {r['config']} | {r['seed']} | {r['training_device']} | {r['training_time_s']:.1f} |")
    en=f'''# Part 4 Test evaluation and final results

The frozen LSTM generators reproduce the main OU setting reasonably well, but retain a small persistence bias. On the slow setting, marginal shape and temporal dependence both show errors on held-out test data. The validation description “memory right” does not fully carry over to this test evaluation. This section reports completed test evaluation; the default-loss test ablation has a runner but has **not been executed**.

## Evaluation protocol

Source snapshot: `{protocol['source_commit']}`. We evaluate the six existing validation-selected `best.pt` checkpoints, three training seeds for each setting. We do not choose a new checkpoint using test results. Dataset generation on CPU reproduces all six original split hashes; train/validation hashes are additionally checked against the saved training histories. The test hashes and full model SHA-256 hashes are recorded in [the protocol](../results/part4/protocol.json) and [test reference metadata](../results/part4/test_reference.json).

Each model supplies 10,000 paths for each of three **new sampling seeds**, compared with the fixed 2,000-path test split. Sampling repeats are first averaged within training seed; the table then reports the mean and sample standard deviation across the three training-seed means. Sampling repeats are not counted as additional trained models. The AR(1) baseline is fitted only on the 10,000 training paths. Its reported spread, and that of the independent exact-OU control, describes three sampling draws, not training variability. These standard deviations are not confidence intervals, and all comparisons share a test reference.

For each metric, the noise-floor denominator is the average of five independent exact-OU batches of 10,000 paths compared with that same test split. These batches are separate from the exact-OU control draws. This matches sample sizes and avoids reusing the training sample as the only floor reference. The denominator remains a finite-sample estimate conditional on one test set. A ratio below one is not evidence of superiority to the true law; fitted AR(1) need not achieve exactly one either.

## Held-out test results

{table}

Main has marginal W1 around 1.26 times the estimated floor and correlation error around 0.61 times the floor. It should be described as **close to the sampling scale with residual discrepancies**, rather than asserting every property was learned. The implied theta averages 0.955 against true theta 1, consistent with slightly excessive persistence. AR(1) has a lower main marginal discrepancy in this evaluation.

Slow has marginal W1 around 5.13 times the floor and correlation error around 3.06 times the floor, with considerable variation between training seeds. The implied theta averages 0.126 against true theta 0.2. Initial variance averages 0.534 against theoretical 0.625 (about 14.6 percent low); the held-out empirical initial variance is approximately 0.602. The old validation reference of 0.671 must not be reused as the test reference.

{seedtable}

The slow histogram for seed 0 contains a central spike and additional clusters at later times. This is direct evidence of an incorrect marginal shape. The correlation-difference heatmap and implied parameters show temporal discrepancies as well. ACF curves can appear visually close when correlations are near one, so raw metric values and noise-normalised errors should accompany the plot. Seed 0 is a fixed illustration, not a newly selected representative; the table includes all seeds.

![Test model comparison](../figures/part4/test_model_comparison.png)

![Main test diagnostics](../figures/part4/main_test_diagnostics.png)

![Slow test diagnostics](../figures/part4/slow_test_diagnostics.png)

## Depth five signature diagnostics

All Part 4 signature evaluations use **depth 5**, original value units, and the same feature map for every model. We report two distinct definitions:

1. `sigw1_d5_raw_full`: the L2 norm of the difference of mean signatures of the entire time-augmented, zero-basepoint path, levels 1 through 5, without factorial weights.
2. `sigw1_d5_factorial_dyadic3`: the **sum of window-level L2 norms**, with level k coordinates multiplied by k factorial, over the existing Part 3 dyadic windows at levels 0 through 3. Time is re-scaled to [0,1] in each window; the basepoint is added only to windows starting at the original initial point. Value scale is one. This matches the tuned objective's feature conventions; it is not a single norm after concatenating windows.

Feature expectations are estimated in float64 and accumulated in chunks before taking the norm. The depth-3 metric in old training histories is retained as historical validation metadata; no training code or past checkpoint selection rule was changed.

{sigtable}

Slow's weighted signature ratio is about 1.60 despite much larger marginal and correlation errors. This supports evaluating additional properties rather than interpreting a small finite-feature discrepancy as equality of path laws. It does not by itself prove which modelling or optimisation mechanism caused failure.

## Parameter calibration and assumptions

We generated 100 independent exact-OU batches per setting, each containing 10,000 paths, and applied the same pooled AR(1) fit. The empirical standard deviations of implied theta were {calibration['main']['summary']['ar1_theta']['std']:.5f} for main and {calibration['slow']['summary']['ar1_theta']['std']:.5f} for slow. This provides context for parameter-estimation noise under the true OU law. It is not a formal p-value for a non-Gaussian trained generator. Invalid OU fits are recorded as JSON null with a validity flag rather than silently clipping a coefficient.

The theoretical reference assumes constant OU parameters, positive theta and sigma, stationary Gaussian initial values independent of future Brownian increments, and exact Gaussian grid transitions. The grid is T=1 and dt=0.02. Stationary variance is sigma squared divided by 2 theta, and stationary ACF is exp(-theta times lag). Changing theta at fixed sigma changes both memory and variance. Main and slow's original datasets share random numbers, so their statistics must not be pooled as independent datasets.

## Computational cost

The following original training times come from Part 3 logs. They exclude validation overhead, and some runs shared the GPU, so they are descriptive rather than controlled timing comparisons.

{'\n'.join(training)}

New CPU sampling benchmarks use {timing['protocol']['threads']} threads, two warmups, seven timed repeats and 2,000 paths per call, excluding checkpoint loading and metric computation. They include random-noise generation and output allocation. Timings depend on the shared host and must not be compared directly with GPU training or sampling times.

{'\n'.join(cost)}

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

Use a new output directory: the evaluator refuses to overwrite an existing run. Runtime versions are recorded in protocol.json; this run used Python {protocol['environment']['python']} and torch {protocol['environment']['torch']} on CPU. Numerical results can vary slightly with runtime and hardware. The source repository's pinned requirements target a different Python/runtime; the current runtime already provided plotting/numerical dependencies, with CPU torch and pytest installed separately.

- `records.csv/json`: all 30 model/sampling evaluations and raw values.
- `summary.csv/json`: nested summaries, preserving the distinction between seed and sampling variability.
- `noise_floors.json`: all five floor draws per setting and their spread.
- `calibration.json`: exact-OU parameter sampling calibration.
- `protocol.json`, `test_reference.json`, `complete.json`: configurations, checksums, reference metadata and successful completion marker for the requested evaluation jobs; this marker does not imply ablation completion.
- `sampling_benchmark.json`: individual measured durations and timing protocol.
- `*_plot_data.npz`: fixed illustrative paths and summaries; plotting does not resample or select checkpoints.

Numerical tests cover agreement with the existing depth-5 objective (including all dyadic windows), chunk-size invariance, unequal-sample W1, correlation's scale blindness, undefined floors, incompatible OU fits and aggregation without pseudoreplication. AI assistance was used for implementing and reviewing Part 4; all reported test numbers were produced by the committed evaluation code.
'''
    Path('docs/part4_evaluation.md').write_text(en)
    zh=f'''# Part 4 你的工作与结果讲解

你负责的是 **Evaluation and final report**：独立检查已经训练好的 LSTM 是否学到了 OU path distribution。6 个已有模型的 test evaluation、AR(1) baseline、depth-5 signature diagnostics、结果图表和 sampling benchmark 已完成。**Default-loss test ablation 只完成运行脚本，6 组完整对照训练尚未执行**。

## 我们具体怎么检查

使用 main 和 slow 各 3 个 validation-selected checkpoints，不重新选择模型。每个模型用 3 个新的 sampling seeds 各生成 10,000 条 paths，与 2,000 条 test paths 比较。先对同一个模型的 3 次采样求平均，再比较 3 个训练 seeds。表里的 LSTM standard deviation 是 training-seed variability，不是 confidence interval。

**Marginal W1** 检查每个时刻的 distribution shape；**Correlation MAE** 检查不同时间之间的 dependence；**Implied theta** 把生成路径拟合成 AR(1)，检查表现出来的 mean-reversion speed。AR(1) baseline 只使用 training data 拟合。Noise floor 来自 5 组独立 exact OU samples，样本数与 generator 相同。它仍然只是一个 finite-sample reference。

{table}

## 汇报时应该怎么说

**Main**：总体接近真实 OU，但不能说所有性质都完全正确。Marginal W1 平均约 1.26 倍 noise floor；theta 约 0.955，低于真值 1，说明仍有较强 persistence。

> “On the held-out test set, the main setting is close to the sampling scale, with a small remaining persistence bias.”

**Slow**：marginal W1 约 5.13 倍 noise floor，correlation error 约 3.06 倍；不能继续直接使用 validation PPT 中的 memory right 作为最终 test 结论。三个模型的差异较大，theta 平均约 0.126，低于真值 0.2。

> “The slow setting retains errors in both marginal shape and temporal dependence, with substantial variation across training seeds.”

**Variance**：Main 理论值 0.125，Slow 理论值 0.625。Slow 生成初值方差约 0.534，相对理论低约 14.6%。Test 的 empirical initial variance 约 0.602，不能沿用 validation 的 0.671 作为新的参照。

## Signature evaluation 已统一 depth 5

我们同时给出 raw full-path depth-5 distance 和 factorial-weighted dyadic depth-5 distance。前者是完整路径的 feature discrepancy；后者沿用 tuned loss 的窗口、起点编码和 k factorial weighting。所有模型使用同一个评价标准。过去训练日志中的 depth-3 validation diagnostic 保留为历史记录，不改变过去模型的选择依据。

{sigtable}

**为什么还需要其他 metrics？** Slow 的 weighted signature ratio 约 1.60，但 marginal W1 仍约 5.13。这说明有限 features 的平均值接近，不保证完整 path distribution 接近。例如把一个过程整体乘以 2，correlation 可以不变，variance 却会变成 4 倍。

## 图应该怎么看

1. [模型比较图](../figures/part4/test_model_comparison.png)：看 3 个 training-seed means 和 descriptive SD；controls 的 spread 来自 sampling repeats。
2. [Main diagnostics](../figures/part4/main_test_diagnostics.png)：上排是 3 个时刻的 marginal histograms；下排是 variance、ACF 和 correlation difference。
3. [Slow diagnostics](../figures/part4/slow_test_diagnostics.png)：后两个 histograms 中的 central spike 和 clusters 显示 distribution shape 错误。ACF 看起来接近时，也应结合误差指标，不能仅凭图形判断。
4. [Main paths](../figures/part4/main_test_paths.png) 和 [Slow paths](../figures/part4/slow_test_paths.png)：独立真实与生成样本，不是一一对应预测。

Illustrations 固定使用 training seed 0 和 sampling repeat 0；所有 seeds 的数值都在表格里，未根据 test 挑选好看的模型。

## 还没完成的 Ablation

旧 default-loss runs 只有日志，没有 checkpoints，因此不能直接计算 test performance。`scripts/train_part4_ablation.py` 已准备好按相同 generator、batch size、steps 和 seeds 补训练，只把 objective 改回 depth 3、无 factorial weighting、无 dyadic windows；**评价阶段仍全部使用 depth 5**。这是 combined objective ablation，不能单独证明每项修改的贡献。

当前没有 GPU，完整匹配训练在 CPU 上预计需要数小时，因此没有生成或宣称 ablation test results。下一步可以运行：

```bash
python -m scripts.train_part4_ablation --device cuda
python -m scripts.evaluate_generator --include-ablation --out results/part4_with_ablation
```

完整的英文 Methods、Results、Discussion、assumptions、computational cost、复现命令与限制，见 [英文报告](part4_evaluation.md)。原始结果见 [records.csv](../results/part4/records.csv)，汇总见 [summary.csv](../results/part4/summary.csv)。
'''
    Path('docs/part4_evaluation_zh.md').write_text(zh)
    print('wrote English report and Chinese hand-off')
    return 0

if __name__=='__main__':raise SystemExit(main())
