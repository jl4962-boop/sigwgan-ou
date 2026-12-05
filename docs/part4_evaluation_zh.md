# Part 4 你的工作与结果讲解

你负责的是 **Evaluation and final report**：独立检查已经训练好的 LSTM 是否学到了 OU path distribution。6 个已有模型的 test evaluation、AR(1) baseline、depth-5 signature diagnostics、结果图表和 sampling benchmark 已完成。**Default-loss test ablation 只完成运行脚本，6 组完整对照训练尚未执行**。

## 我们具体怎么检查

使用 main 和 slow 各 3 个 validation-selected checkpoints，不重新选择模型。每个模型用 3 个新的 sampling seeds 各生成 10,000 条 paths，与 2,000 条 test paths 比较。先对同一个模型的 3 次采样求平均，再比较 3 个训练 seeds。表里的 LSTM standard deviation 是 training-seed variability，不是 confidence interval。

**Marginal W1** 检查每个时刻的 distribution shape；**Correlation MAE** 检查不同时间之间的 dependence；**Implied theta** 把生成路径拟合成 AR(1)，检查表现出来的 mean-reversion speed。AR(1) baseline 只使用 training data 拟合。Noise floor 来自 5 组独立 exact OU samples，样本数与 generator 相同。它仍然只是一个 finite-sample reference。

| Setting | Model | Marginal W1 / floor | Correlation MAE / floor | Implied theta | Var at t=0 |
|---|---|---:|---:|---:|---:|
| main | LSTM tuned | 1.262 ± 0.227 | 0.615 ± 0.101 | 0.955 ± 0.015 | 0.126 ± 0.003 |
| main | Fitted AR(1) | 0.938 ± 0.063 | 0.602 ± 0.025 | 0.973 ± 0.004 | 0.127 ± 0.001 |
| main | Exact OU control | 0.964 ± 0.079 | 0.749 ± 0.238 | 1.000 ± 0.012 | 0.126 ± 0.001 |
| slow | LSTM tuned | 5.126 ± 2.601 | 3.063 ± 1.343 | 0.126 ± 0.068 | 0.534 ± 0.017 |
| slow | Fitted AR(1) | 1.233 ± 0.204 | 1.788 ± 0.579 | 0.191 ± 0.008 | 0.649 ± 0.003 |
| slow | Exact OU control | 0.947 ± 0.101 | 0.948 ± 0.337 | 0.197 ± 0.006 | 0.625 ± 0.006 |

## 汇报时应该怎么说

**Main**：总体接近真实 OU，但不能说所有性质都完全正确。Marginal W1 平均约 1.26 倍 noise floor；theta 约 0.955，低于真值 1，说明仍有较强 persistence。

> “On the held-out test set, the main setting is close to the sampling scale, with a small remaining persistence bias.”

**Slow**：marginal W1 约 5.13 倍 noise floor，correlation error 约 3.06 倍；不能继续直接使用 validation PPT 中的 memory right 作为最终 test 结论。三个模型的差异较大，theta 平均约 0.126，低于真值 0.2。

> “The slow setting retains errors in both marginal shape and temporal dependence, with substantial variation across training seeds.”

**Variance**：Main 理论值 0.125，Slow 理论值 0.625。Slow 生成初值方差约 0.534，相对理论低约 14.6%。Test 的 empirical initial variance 约 0.602，不能沿用 validation 的 0.671 作为新的参照。

## Signature evaluation 已统一 depth 5

我们同时给出 raw full-path depth-5 distance 和 factorial-weighted dyadic depth-5 distance。前者是完整路径的 feature discrepancy；后者沿用 tuned loss 的窗口、起点编码和 k factorial weighting。所有模型使用同一个评价标准。过去训练日志中的 depth-3 validation diagnostic 保留为历史记录，不改变过去模型的选择依据。

| Setting | Model | Raw full-path depth-5 / floor | Factorial dyadic depth-5 / floor |
|---|---|---:|---:|
| main | tuned | 0.881 ± 0.313 | 0.980 ± 0.176 |
| main | ar1 | 0.955 ± 0.142 | 1.047 ± 0.123 |
| main | exact_ou | 0.800 ± 0.227 | 0.950 ± 0.146 |
| slow | tuned | 4.001 ± 1.605 | 1.599 ± 0.432 |
| slow | ar1 | 1.637 ± 0.541 | 1.551 ± 0.205 |
| slow | exact_ou | 0.948 ± 0.201 | 1.029 ± 0.115 |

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
