# 报告草稿：Ornstein–Uhlenbeck 过程与数据（中文）

> 草稿，供合并进最终报告。图引用的是 `figures/part1/` 下的文件，数值来自 `figures/part1/validation_summary.json`。

## X.1 Ornstein–Uhlenbeck 过程

我们以 Ornstein–Uhlenbeck（OU）过程作为目标分布。它由下面的随机微分方程定义：

$$
dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \theta>0,\ \sigma>0,
$$

其中 $W$ 是标准布朗运动，$\mu$ 是长期均值，$\theta$ 是均值回归速度，$\sigma$ 是波动率。对 $e^{\theta t}X_t$ 应用 Itô 公式，可以得到显式解：

$$
X_t = \mu + (X_0-\mu)e^{-\theta t} + \sigma\int_0^t e^{-\theta(t-u)}\,dW_u .
$$

右边的随机积分的被积函数是确定性的，所以它服从均值为零的高斯分布，方差由 Itô 等距给出：$\sigma^2\int_0^t e^{-2\theta(t-u)}du = \frac{\sigma^2}{2\theta}(1-e^{-2\theta t})$。设 $X_0\sim N(m_0,v_0)$ 且与 $W$ 独立，则

$$
\mathbb{E}[X_t] = \mu + (m_0-\mu)e^{-\theta t},\qquad
\operatorname{Var}[X_t] = v_0 e^{-2\theta t} + \frac{\sigma^2}{2\theta}\left(1-e^{-2\theta t}\right),
$$

$$
\operatorname{Cov}[X_s,X_t] = e^{-\theta|t-s|}\operatorname{Var}[X_{\min(s,t)}].
$$

OU 过程有唯一的平稳分布 $N\!\left(\mu,\ \sigma^2/(2\theta)\right)$。若 $X_0$ 服从该分布，则整个过程平稳：各时刻的均值为 $\mu$、方差为 $\sigma^2/(2\theta)$，自相关函数为 $\rho(h)=e^{-\theta|h|}$。所以 $\theta$ 直接决定了记忆长度，半衰期是 $\ln 2/\theta$。

## X.2 精确离散化

在步长为 $\Delta$ 的等距网格 $t_k=k\Delta$ 上，由显式解可以直接得到精确的转移分布：

$$
X_{t_{k+1}} = \mu + (X_{t_k}-\mu)e^{-\theta\Delta} + \sigma\sqrt{\frac{1-e^{-2\theta\Delta}}{2\theta}}\;Z_{k+1},\qquad Z_{k+1}\overset{\text{iid}}{\sim}N(0,1).
$$

也就是说，在网格上采样的 OU 恰好是一个 AR(1) 过程 $X_{k+1}=a+bX_k+s\,Z_{k+1}$，其中

$$
b=e^{-\theta\Delta},\quad a=\mu(1-b),\quad s^2=\frac{\sigma^2}{2\theta}(1-b^2).
$$

我们用这个递推生成数据。因此网格上的有限维分布与真实 OU 完全一致，不存在 Euler–Maruyama 格式那样的离散化偏差。作为检验，我们在很粗的步长 $\Delta=0.5$ 下从 $X_0=1$ 出发模拟到 $T=1$（$\theta=1,\sigma=0.5$）：样本方差与精确值 $0.108$ 吻合，而 Euler 格式给出的是 $0.156$。

## X.3 实验设置

| | 主实验 `main` | 对比 `slow` |
|---|---|---|
| $(\theta,\mu,\sigma)$ | $(1,\,0,\,0.5)$ | $(0.2,\,0,\,0.5)$ |
| 平稳方差 $\sigma^2/(2\theta)$ | 0.125 | 0.625 |
| 半衰期 $\ln 2/\theta$ | 0.69 | 3.47 |
| $\rho(1)=e^{-\theta}$ | 0.37 | 0.82 |

两个配置的时间网格相同：$T=1$，$\Delta=0.02$，共 $L=51$ 个点。初值从平稳分布抽样，所以每条路径都是平稳的。每个配置生成训练、验证、测试三个集合，各 10000、2000、2000 条路径，随机种子分别为 0、1、2。两个配置使用相同的种子（共同随机数），使两者的差异只来自参数。数据以形状 $(N, L, 1)$ 的 float32 张量保存，内部计算用 float64。

选择慢回归配置是为了检验更难的情形：$\theta=0.2$ 时半衰期是观测窗口的三倍多，一条路径在窗口内只表现出很弱的回归，接近随机游走。生成器需要从短窗口中识别出这种微弱的均值回归。

## X.4 数据验证

图 X.1（`validation_main.png`）和图 X.2（`validation_slow.png`）将训练集的经验统计量与理论值进行比较：

- **均值和方差：** 在全部 51 个时刻，经验均值和方差都落在理论值 ±2 个 Monte Carlo 标准误差之内。主实验的最大 $|z|$ 分别为 1.10 和 1.87，慢回归为 0.41 和 1.45。
- **自相关：** 经验自相关函数与 $e^{-\theta h}$ 的最大绝对偏差，主实验是 0.015，慢回归是 0.004。
- **边缘分布：** $t=T$ 处的直方图与 $N(\mu,\sigma^2/(2\theta))$ 的密度吻合。
- **一步转移：** $(X_k, X_{k+1})$ 散点的 OLS 斜率与理论值 $b=e^{-\theta\Delta}$ 一致。

图 X.3（`compare_main_slow.png`）并排展示了两个配置的样本路径和自相关函数。

## X.5 参数化基准：AR(1) 估计

由 X.2 节，在网格上可以用 AR(1) 精确地参数化 OU。我们据此构造一个参数化基准：把训练集所有路径的相邻观测 $(X_k,X_{k+1})$ 合并（共 $10000\times 50=500{,}000$ 对），做 OLS 回归得到 $(\hat a,\hat b,\hat s)$，再反解出

$$
\hat\theta=-\frac{\ln\hat b}{\Delta},\qquad \hat\mu=\frac{\hat a}{1-\hat b},\qquad \hat\sigma=\hat s\sqrt{\frac{2\hat\theta}{1-\hat b^2}} .
$$

然后用这组估计参数，以拟合出的平稳分布为初值，用同样的精确格式模拟新路径。

| 配置 | 真值 $(\theta,\mu,\sigma)$ | 估计 $(\hat\theta,\hat\mu,\hat\sigma)$ | $\hat\theta$ 的抽样标准差 |
|---|---|---|---|
| main | (1, 0, 0.5) | (0.986, 0.001, 0.499) | 0.015 |
| slow | (0.2, 0, 0.5) | (0.191, 0.004, 0.499) | 0.0066 |

抽样标准差是在 200 个独立的同规模训练集上重复估计得到的。两组估计与真值的偏差都在 1.5 个标准差以内。$\theta$ 的相对误差在慢回归下（3.3%）是主实验下（1.5%）的两倍多，这说明在 $T=1$ 的短窗口里，慢回归的强度本身就难以确定。

这个基准的模型类是正确的，因此它给出的是"已知数据来自 OU 时所能达到的效果"，应当作为生成器的参照上限，而不是需要超越的对手。
