# 第二部分交接：Signature 与损失函数

第二部分已完成：用纯 PyTorch 实现可求导的 Sig-Wasserstein loss，可以接入第三部分的生成器。

## 1. 输入要求

- 真实数据和生成器输出均为 `(batch, 51, 1)`，使用 `float32`，表示原始 OU 路径数值。
- 51 个时间点对应 `0, 0.02, ..., 1`；真实和生成的 batch 大小可以不同。
- 生成器需要生成随机初值，不能把第一个点固定为 0。
- 直接传入原始路径，不用自行添加时间、减去初值或做累计和。

损失内部会添加时间通道和零基点，分别用于保留时间结构和初值信息。默认三阶 signature，每条路径得到 14 个特征。

## 2. 如何接入训练

下面的代码放入第三部分训练脚本；`generator`、`optimizer` 和 `noise` 由第三部分提供。

```python
import torch
from sigwgan_ou.data import load_split
from sigwgan_ou.signatures import SigWassersteinLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator = generator.to(device=device, dtype=torch.float32)
# 移动模型后，再用 generator.parameters() 创建 optimizer。

# 训练前执行一次：预计算真实训练集的平均 signature。
train = load_split("main", "train")  # slow 实验改成 "slow"
criterion = SigWassersteinLoss(train, depth=3).to(device)

# 以下放入训练循环，noise 的形状由生成器定义。
noise = noise.to(device=device, dtype=torch.float32)
optimizer.zero_grad()
fake = generator(noise)             # 必须输出 (batch, 51, 1)
loss = criterion(fake)              # 返回一个标量
loss.backward()
optimizer.step()
```

注意：

- 生成器、输出和损失使用相同的设备及 dtype。
- 不要对 `fake` 使用 `.detach()`、转成 NumPy，或在 `no_grad()` 中生成，否则梯度无法传回。
- 训练目标只用训练集初始化；验证集用于调参，测试集留给最终评估。
- 保存损失状态可用 `criterion.state_dict()`，同时记录 `depth=3`、`basepoint=True`、路径形状和数据配置；恢复时使用相同配置。

## 3. 损失是什么，已经验证了什么

依据论文 *Sig-Wasserstein GANs for Time Series Generation* 第 4.1 节公式 (7)：

```text
loss = ‖真实路径的平均 signature − 生成路径的平均 signature‖₂
```

先分别求平均，再计算 L2 距离，无需逐条配对，也无需训练判别器。三阶及当前增广方式是本项目的默认配置，可用验证集继续调整。

已验证数学公式、自动求导及梯度传回 LSTM 参数。小型 LSTM 使用固定噪声更新 60 步，结果为：

| 数据配置 | 初始损失 | 最终损失 |
|---|---:|---:|
| main | 0.3033 | 0.0490 |
| slow | 0.5152 | 0.3511 |

这说明损失能驱动优化，**不代表正式训练完成或生成质量达标**。二至四阶对比还发现，二阶对打乱时间顺序不够敏感。后续需要结合路径图、分布、方差和自相关评估，不能只看损失大小。

## 4. 文件和验证命令

| 文件 | 内容 |
|---|---|
| `sigwgan_ou/signatures/core.py` | 预处理、signature 和损失实现 |
| `tests/test_signatures.py` | 数学正确性及梯度测试 |
| `scripts/validate_signatures.py` | 阶数对比与小型 LSTM 验证 |
| `figures/part2/main_validation.png`、`slow_validation.png` | 验证图 |
| `figures/part2/main_summary.json`、`slow_summary.json` | 图对应的数值与梯度记录 |

在项目根目录、已激活 Python 环境的终端中运行：

```bash
python -m pytest tests/test_signatures.py -v
python -m scripts.validate_signatures --config main
python -m scripts.validate_signatures --config slow
```

若缺少数据，先运行 `python -m scripts.generate_ou_data`。测试结果显示在终端，验证图和数值写入 `figures/part2/`。此前全项目测试结果为 **54 通过，1 项 CUDA 测试跳过**。

下一位同学需要完成：搭建正式生成器、接入上述损失、训练并保存模型，再与第四部分一起评估生成质量。
