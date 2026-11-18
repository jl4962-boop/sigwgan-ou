# 第 1 部分：OU 数据生成 —— 交接文档

> 读者：接手第 2 部分（LSTM 生成器 / Signature-Wasserstein 损失）和第 3 部分（训练与评估）的队友。
> 读完这份文档，你应该能直接 `import` 第 1 部分的代码拿到数据、理论量和 baseline，而不需要读源码。

---

## 0. 三分钟上手

```bash
pip install -r requirements.txt

python -m scripts.generate_ou_data          # 生成数据 -> data/ou/{main,slow}/  (~2 秒)
python -m scripts.generate_ou_data --check  # 可选：校验你生成的数据和我的逐位一致
python -m scripts.fit_ar1_baseline          # 拟合 AR(1) baseline 并采样
python -m scripts.plot_ou_validation        # 重画验证图 -> figures/part1/  (~12 秒)
python -m pytest                            # 42 个测试，~3 秒
```

所有命令都在**仓库根目录**运行。`data/` 在 `.gitignore` 里，不进仓库，每个人自己用脚本生成；固定 seed 加 CPU 生成，保证大家拿到的数据逐位相同（见 §6）。

```python
from sigwgan_ou.data import load_split, OU_CONFIGS, make_time_grid

train = load_split("main", "train")      # torch.float32, shape (10000, 51, 1)
times = make_time_grid()                 # shape (51,), 0.00, 0.02, ..., 1.00
params = OU_CONFIGS["main"]              # OUParams(theta=1.0, mu=0.0, sigma=0.5)
```

---

## 1. 做了什么

| 文件 | 作用 |
|---|---|
| `sigwgan_ou/data/ou.py` | OU 精确模拟 `simulate_ou`（支持 `device`、`seed`/`generator`、三种初值），以及理论均值、方差、协方差（矩阵）、相关系数、自相关函数 |
| `sigwgan_ou/data/stats.py` | 经验统计量：逐时刻均值/方差、经验 ACF、经验协方差矩阵。**对生成器的输出同样适用**，第 3 部分评估可以直接用 |
| `sigwgan_ou/data/io.py` | 数据集读写：`load_split` / `load_all` / `load_meta` |
| `sigwgan_ou/data/generate.py` | 固定的数据集规格（大小、seed）和 `generate_ou_dataset` |
| `sigwgan_ou/baselines/ar1.py` | 参数化 baseline：`fit_ar1` 做 OLS 估计，`AR1Baseline` 先拟合再模拟 |
| `scripts/generate_ou_data.py` | 生成两套数据，`--check` 用来校验复现 |
| `scripts/fit_ar1_baseline.py` | 在 train 上拟合 baseline，保存参数和 2000 条采样 |
| `scripts/plot_ou_validation.py` | 验证图和数值汇总 `validation_summary.json` |
| `tests/` | 单元测试：`test_ou.py`、`test_ar1.py`、`test_io.py` |
| `figures/part1/` | 验证图（这些进仓库，报告会引用） |
| `docs/report_ou_zh.md`、`docs/report_ou_en.md` | 报告中 OU 部分的中英文草稿 |

另外有三处小改动：
- `requirements.txt` 加了 `pytest==9.1.1` 和它的依赖，版本都锁定了。
- `.gitignore` 加了 `/data/`。**前面的斜杠不能省**：写成 `data/` 会把 `sigwgan_ou/data/` 这个代码目录也一起忽略掉。
- 新增 `pytest.ini`，让 `pytest` 在根目录就能找到包。

---

## 2. 设计决定和理由

| 项目 | 取值 | 理由 / 备注 |
|---|---|---|
| 过程 | dX = θ(μ − X)dt + σ dW | |
| 主实验 `main` | θ=1, μ=0, σ=0.5 | 平稳方差 σ²/(2θ) = 0.125，半衰期 ln2/θ ≈ 0.69 |
| 对比 `slow` | θ=0.2, μ=0, σ=0.5 | 平稳方差 0.625，半衰期 ≈ 3.47，**比窗口长度 T=1 还长** |
| 时间网格 | T=1, Δ=0.02, L=51 | t_k = kΔ，k=0..50，共 50 步 |
| 初值 | X₀ ~ N(μ, σ²/(2θ)) | 从平稳分布出发，整段路径都是平稳的，各时刻的边缘分布相同 |
| 模拟方法 | 精确高斯转移 | 没有离散化误差，网格上的有限维分布就是真实的 OU 分布 |
| 数值精度 | 内部 float64 计算，存储 float32 | 训练用 float32 足够；理论检验用 float64 计算 |
| 数据集 | train/val/test = 10000/2000/2000 | seed 分别是 0/1/2 |
| 两套参数的 seed | **相同**（共同随机数） | main 和 slow 只差在参数上，对比更干净；副作用见 §7 |
| 存储格式 | `.pt`，形状 (N, L, 1)，只存数值 | 文件里是裸 tensor，**不带时间列** |
| 生成设备 | 默认 CPU | CPU 和 CUDA 的随机数流不同，用 CPU 才能跨机器复现 |
| baseline seed | 3 | 跟 0/1/2 错开 |

### 精确模拟公式

对任意步长 Δ：

  X_{t+Δ} = μ + (X_t − μ)·e^{−θΔ} + σ·√((1 − e^{−2θΔ}) / (2θ)) · Z，Z ~ N(0,1)

写成 AR(1) 就是 X_{k+1} = a + b·X_k + s·Z，其中 b = e^{−θΔ}，a = μ(1 − b)，s² = σ²/(2θ)·(1 − b²)。
`OUParams.ar1_coefficients(dt)` 返回 `(a, b, s)`。

---

## 3. 数据格式

```
data/ou/
├── main/                    # θ=1
│   ├── train.pt             # float32, (10000, 51, 1), seed 0
│   ├── val.pt               # float32, (2000, 51, 1),  seed 1
│   ├── test.pt              # float32, (2000, 51, 1),  seed 2
│   ├── meta.json            # 参数、网格、seed、形状、sha256
│   ├── ar1_fit.json         # baseline 拟合结果（fit_ar1_baseline 生成）
│   └── ar1_samples.pt       # baseline 采样，float32, (2000, 51, 1), seed 3
└── slow/                    # θ=0.2，结构同上
```

- 第 0 维是路径，第 1 维是时间（t_k = 0.02·k），第 2 维是通道（只有 1 个）。
- 文件里只有数值，没有时间列。要时间就用 `make_time_grid(T, dt)` 重建；`T` 和 `dt` 也写在 `meta.json` 的 `grid` 字段里。
- 直接读也可以：`torch.load("data/ou/main/train.pt", weights_only=True)`。

---

## 4. API 参考

所有函数都是 torch 实现。下面没特别说明的，形状都是 `(N, L, 1)`。

### 参数和网格（`sigwgan_ou.data.ou`）

```python
OUParams(theta, mu, sigma)          # frozen dataclass；theta、sigma 必须 > 0
  .stationary_var / .stationary_std
  .ar1_coefficients(dt) -> (a, b, s)
  .to_dict()
OU_CONFIGS = {"main": OUParams(1.0, 0.0, 0.5), "slow": OUParams(0.2, 0.0, 0.5)}
DEFAULT_T = 1.0;  DEFAULT_DT = 0.02;  DEFAULT_LENGTH = 51
make_time_grid(T=1.0, dt=0.02, *, device=None, dtype=float32) -> (L,)
```

### 模拟

```python
simulate_ou(n_paths, params, *, T=1.0, dt=0.02,
            x0="stationary",        # 或者一个数（固定起点），或者 (N,) / (N,1) 的 tensor
            seed=None,              # 在 device 上新建一个 Generator；跟 generator 二选一
            generator=None,
            device=None,            # 默认 CPU
            dtype=torch.float32) -> (N, L, 1)
```

随机数是一次性抽出来的，形状 `(N, L)`：第 0 列只用于平稳初值，第 1 到 L−1 列驱动各步。所以同一个 seed、不同的 `x0`，每一步的噪声完全相同（有测试覆盖）。

### 理论量

每个函数都有 `x0="stationary"` 或"一个数"两种起点可选，返回 float64。

```python
ou_mean(t, params, x0)              # E[X_t]
ou_variance(t, params, x0)          # Var[X_t]
ou_covariance(s, t, params, x0)     # Cov[X_s, X_t]，s 和 t 可以广播
ou_covariance_matrix(times, params, x0)  # (L, L)
ou_correlation(s, t, params, x0)
ou_autocorrelation(lags, params)    # 平稳 ACF：exp(−θ|h|)，h 以时间为单位（步数 × dt）
```

一般起点 X₀ ~ N(m₀, v₀) 下的公式（固定起点取 v₀ = 0）：
- E[X_t] = μ + (m₀ − μ)e^{−θt}
- Var[X_t] = v₀e^{−2θt} + σ²/(2θ)·(1 − e^{−2θt})
- Cov[X_s, X_t] = e^{−θ|t−s|}·Var[X_{min(s,t)}]

### 经验统计（`sigwgan_ou.data.stats`）

输入 `(N, L, 1)` 或 `(N, L)` 都可以。

```python
marginal_mean(x) -> (L,)
marginal_variance(x, unbiased=True) -> (L,)
empirical_acf(x, max_lag=None) -> (max_lag+1,)  # 每列先在路径间标准化，再对 t 取平均
empirical_covariance_matrix(x) -> (L, L)
```

### 读写（`sigwgan_ou.data.io`）

```python
load_split(config, split, root="data/ou", *, device=None) -> (N, L, 1)
load_all(config, root="data/ou", *, device=None) -> {"train": ..., "val": ..., "test": ...}
load_meta(config, root="data/ou") -> dict
tensor_sha256(x) -> str
```

### Baseline（`sigwgan_ou.baselines`）

```python
fit = fit_ar1(paths, dt=0.02)       # 把所有路径的相邻点合在一起做 OLS
fit.a, fit.b, fit.resid_std, fit.theta, fit.mu, fit.sigma, fit.n_pairs, fit.params

base = AR1Baseline(T=1.0, dt=0.02).fit(train)
fake = base.sample(2000, seed=3, device=None)   # (2000, 51, 1)，从拟合出的平稳分布出发
```

参数换算：θ̂ = −ln(b̂)/Δ，μ̂ = â/(1 − b̂)，σ̂ = ŝ·√(2θ̂/(1 − b̂²))。
如果 b̂ 不在 (0, 1) 之内，说明数据跟均值回归的 OU 不一致，会抛出 `ValueError`。
`AR1Baseline.sample` 的调用方式跟一个生成器一样，第 3 部分可以把它和 LSTM 生成器放进同一个评估流程。

---

## 5. 后面几部分怎么接

### 第 2 部分：训练数据

```python
from torch.utils.data import DataLoader, TensorDataset
from sigwgan_ou.data import load_split, make_time_grid

device = "cuda" if torch.cuda.is_available() else "cpu"
train = load_split("main", "train", device=device)          # (10000, 51, 1)
loader = DataLoader(TensorDataset(train), batch_size=256, shuffle=True)
```

**时间通道：** 数据只存数值。签名（signature）方法通常要做时间增广，也就是把 t 拼成一个额外的通道：

```python
t = make_time_grid(device=device).view(1, -1, 1).expand(x.shape[0], -1, -1)
x_aug = torch.cat([t, x], dim=-1)    # (N, 51, 2)
```

要不要加、要不要再做 lead-lag 或 basepoint 增广，由第 2 部分决定。第 1 部分不做任何增广。

**生成器的初值：** 真实数据的 X₀ 服从 N(0, 0.125)，**不是固定的 0**。生成器要么学会这个初值分布，要么在评估时把 X₀ 作为条件输入。这一点在设计生成器之前需要先定下来。

### 第 3 部分：评估

真实数据、生成器输出和 AR(1) baseline 都可以跟理论量和 test 集对比：

```python
from sigwgan_ou.data import (OU_CONFIGS, make_time_grid, ou_mean, ou_variance,
                             ou_autocorrelation, marginal_mean, marginal_variance, empirical_acf)
p = OU_CONFIGS["main"]; times = make_time_grid(dtype=torch.float64)
err_var = (marginal_variance(fake) - ou_variance(times, p)).abs().max()
err_acf = (empirical_acf(fake) - ou_autocorrelation(torch.arange(51) * 0.02, p)).abs().max()
theta_hat = fit_ar1(fake).theta      # 生成的路径隐含的 θ，可以直接跟真值 1.0 比
```

`scripts/plot_ou_validation.py` 里的 `moment_checks` 计算的是 z-score（偏差除以 Monte Carlo 标准误差），可以直接复用来评估生成器。

---

## 6. 复现和校验

- 生成默认用 CPU。`python -m scripts.generate_ou_data --check` 会在内存里重新生成数据，并跟 `meta.json` 里的 sha256 逐个比对。
- `--device cuda` 能跑，但随机数流不同，得到的数据会跟下表不一样。如果要用 GPU 生成，请在报告里注明。
- 我的环境：torch 2.15.0（CPU）、Python 3.13。

| config | split | sha256（前 16 位） |
|---|---|---|
| main | train | `42437c0c242d08d2` |
| main | val | `0d1fe76d528678f1` |
| main | test | `fe9ebfb0bc5db155` |
| slow | train | `82da71db9a47bd7b` |
| slow | val | `c0c5d365309c7178` |
| slow | test | `34596b80242b1f78` |

完整哈希在各自的 `meta.json` 里。

---

## 7. 验证结果

完整数值见 `figures/part1/validation_summary.json`；图在 `figures/part1/validation_main.png`、`validation_slow.png`、`compare_main_slow.png`。

**数据和理论一致。** 51 个时刻上，均值和方差的 z-score 绝对值都小于 2：main 的 train 最大 |z| 分别是 1.10 和 1.87，slow 是 0.41 和 1.45。ACF 跟 exp(−θh) 的最大偏差：main 0.015，slow 0.004。

**AR(1) baseline 的拟合结果（在 train 上）：**

| config | 真值 θ / μ / σ | 拟合值 θ̂ / μ̂ / σ̂ | 200 次重复模拟下 θ̂ 的标准差 |
|---|---|---|---|
| main | 1.0 / 0 / 0.5 | 0.986 / 0.001 / 0.499 | 0.015（相对 1.5%） |
| slow | 0.2 / 0 / 0.5 | 0.191 / 0.004 / 0.499 | 0.0066（相对 3.3%） |

两个 θ̂ 跟真值的偏差分别约为 0.9 和 1.4 个 Monte Carlo 标准差，属于正常的抽样误差。σ 估计得最准（标准差约 0.0005），θ 次之，μ 在 slow 下最差（标准差 0.026）。

---

## 8. 注意事项

1. **AR(1) baseline 很强。** 它的模型类是对的：OU 在网格上恰好就是 AR(1)。所以它代表"知道是 OU 时能做到多好"的参照，LSTM 生成器不太可能超过它。报告里应该把它当参照线，而不是当作要打败的对手。
2. **slow 配置更难。** θ=0.2 的半衰期是 3.47，比窗口 T=1 长得多：一条路径在窗口内几乎是一个带微弱回拉的随机游走，ACF 在 h=1 时还有 0.82。从短窗口里学到"均值回归"本身就比较难，θ̂ 的相对误差是 main 的两倍多。如果生成器在 slow 上 θ 学偏了，要先跟这个统计下限比。
3. **main 和 slow 用了同一组 seed。** 两套数据用的是同一组 N(0,1) 随机数：标准化后的初值完全一致（`test_io.py` 里有测试），每一步的噪声也相同，只是 b 和 s 不同。画在一起时会看到两组路径形状相似，这是刻意的设计，不是 bug。但也意味着**不能把两套数据当作独立样本合在一起做统计检验**。
4. **初值不是 0**，见 §5。
5. **存储是 float32。** 计算理论比较时先 `.double()`，否则方差误差会混进 float32 舍入的影响（量级很小，但测试容差很紧时会出现）。
6. `simulate_ou` 自带 `@torch.no_grad()`，不会参与反向传播。它只是数据生成器，不是可微的模型组件。

---

## 9. 测试

`python -m pytest`：共 42 个测试通过，1 个跳过（CUDA 测试，没有 GPU 时自动跳过）。覆盖内容：

- **参数和网格：** 配置值、非法参数、网格必须整除
- **模拟 API：** 形状、dtype、seed 可复现、generator 和 seed 等价、三种初值、device 参数
- **精确性：**
  - 由输出反推出的噪声恰好等于种子对应的 N(0,1) 抽样
  - 不同初值的两条路径之差恰好是 (x₀ − x₀')·b^k
  - 在 Δ=0.5 的粗网格上，方差与精确公式一致，并且明显偏离 Euler 格式的结果
- **Monte Carlo 对理论：** 平稳均值、方差、自协方差；固定起点下的完整协方差矩阵（全部用 5 个标准误差作为容差，seed 固定，结果确定）
- **理论公式：** 边界情形（t=0、t→∞）、矩阵对称且正定
- **AR(1)：** 参数恢复、拟合值与 `ar1_coefficients` 自洽、拒绝非均值回归的数据、`sample` 接口
- **读写：** 写入后读回一致、完整生成流程、确定性、共同随机数

---

## 10. 没做的事 / 可以扩展的方向

- 没有做多维 OU，也没有做非平稳起点的数据集。函数本身支持固定起点，需要的话改 `generate.py` 就行。
- 没有做数据标准化。OU 数据的尺度已经是 O(1)，如果第 2 部分想做，建议用 train 的统计量，并把均值和标准差记下来，以便反标准化。
- baseline 只有 AR(1)。如果想要一个"模型类错误"的对照（比如独立同分布的高斯，或者随机游走），可以加在 `sigwgan_ou/baselines/` 下面，接口跟 `AR1Baseline` 保持一致（`.fit(paths)` 和 `.sample(n, seed=...)`）。
