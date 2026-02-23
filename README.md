# Randomized Smoothing —— Jittor 复现

> **论文**：[Certified Adversarial Robustness via Randomized Smoothing](https://arxiv.org/abs/1902.02918)
> **原作者**：Jeremy Cohen, Elan Rosenfeld, J. Zico Kolter
> **发表**：ICML 2019
> **本复现框架**：[Jittor](https://cg.cs.tsinghua.edu.cn/jittor/)
> **复现作者**：严苑毓，南开大学

---

## 项目简介

Randomized Smoothing（RS）是对抗鲁棒性领域的里程碑工作，通过在输入上叠加高斯噪声构造平滑分类器，并利用 Neyman-Pearson 引理给出严格的 ℓ₂ 认证半径，首次实现了 ImageNet 规模下的可证明鲁棒性。

本项目基于 **Jittor** 框架对原论文进行完整复现，在 CIFAR-10 数据集上验证了核心算法的正确性，复现结果与原论文趋势高度吻合。

---

## 项目结构

```
.a
├── train.py              # 训练脚本（带噪声增强）
├── certify.py            # 认证脚本（蒙特卡洛认证）
├── predict.py            # 预测脚本（快速预测模式）
├── core.py               # 平滑分类器核心实现（Smooth 类）
├── architectures.py      # 网络架构定义（ResNet-110 for CIFAR-10）
├── datasets.py           # 数据集加载（手动 pickle 加载，无需 torchvision）
├── train_utils.py        # 训练工具函数
├── analyze.py            # 认证结果分析与绘图
├── analyze_predict.py    # 预测结果分析
├── visualize.py          # 噪声可视化
├── environment.yml       # Anaconda 环境配置文件
├── requirements.txt      # pip 依赖列表
└── README.md
```

---

## 环境配置

> ⚠️ **注意**：Jittor 与 Windows 之间存在兼容性问题，本项目运行环境为 **WSL（Windows Subsystem for Linux）**，推荐使用 Ubuntu 20.04 或 22.04 子系统。

### 方式一：直接导入 Anaconda 环境（推荐，网络良好时）

```bash
conda env create -f environment.yml
conda activate jittor_env
```

### 方式二：通过 requirements.txt 手动安装（推荐，网络较慢时）

```bash
# 创建并激活环境
conda create -n jittor_env python=3.9
conda activate jittor_env

# 安装依赖
pip install -r requirements.txt
```

### 验证安装

```bash
python -c "import jittor as jt; jt.flags.use_cuda=1; print(jt.array([1,2,3]))"
```

输出正常则说明 Jittor 及 CUDA 环境配置成功。

---

## 数据准备

本项目使用 **CIFAR-10** 数据集，**无需手动下载**，训练脚本首次运行时会自动从网络下载并解压到 `./dataset_cache/` 目录：

```
dataset_cache/
└── cifar-10-batches-py/
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

如网络受限，也可手动下载后放置到上述路径：

```bash
# 手动下载
wget https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P ./dataset_cache/
cd dataset_cache && tar -xzf cifar-10-python.tar.gz && cd ..
```

---

## 模型训练

在四种噪声强度下分别训练 ResNet-110，对应论文中的四条认证曲线：

```bash
conda activate jittor_env
cd /path/to/randomized-smoothing-jittor

# σ = 0.12
python train.py cifar10 cifar_resnet110 \
    models/cifar10/resnet110/noise_0.12 \
    --batch 128 --noise_sd 0.12 --epochs 90 --gpu

# σ = 0.25
python train.py cifar10 cifar_resnet110 \
    models/cifar10/resnet110/noise_0.25 \
    --batch 128 --noise_sd 0.25 --epochs 90 --gpu

# σ = 0.50
python train.py cifar10 cifar_resnet110 \
    models/cifar10/resnet110/noise_0.50 \
    --batch 128 --noise_sd 0.50 --epochs 90 --gpu

# σ = 1.00
python train.py cifar10 cifar_resnet110 \
    models/cifar10/resnet110/noise_1.00 \
    --batch 128 --noise_sd 1.00 --epochs 90 --gpu
```

训练完成后 checkpoint 保存在各 `models/` 子目录下：
- `checkpoint.pth.tar`：最新 epoch 权重
- `best.pth.tar`：验证集最优权重
- `log.txt`：训练日志（epoch / loss / acc）

### 主要训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--batch` | 128 | batch size |
| `--epochs` | 90 | 训练轮数 |
| `--lr` | 0.1 | 初始学习率 |
| `--lr_step_size` | 30 | 学习率衰减步长 |
| `--gamma` | 0.1 | 学习率衰减系数 |
| `--noise_sd` | 0.0 | 训练噪声标准差 σ |
| `--gpu` | False | 是否使用 GPU |

---

## 模型认证

对训练好的模型进行蒙特卡洛认证，生成认证结果文件：

```bash
# σ = 0.12
python certify.py cifar10 \
    models/cifar10/resnet110/noise_0.12/best.pth.tar 0.12 \
    data/certify/cifar10/resnet110/noise_0.12/test/sigma_0.12 \
    --skip 20 --N 100000 --alpha 0.001 --batch 400 --gpu

# σ = 0.25
python certify.py cifar10 \
    models/cifar10/resnet110/noise_0.25/best.pth.tar 0.25 \
    data/certify/cifar10/resnet110/noise_0.25/test/sigma_0.25 \
    --skip 20 --N 100000 --alpha 0.001 --batch 400 --gpu

# σ = 0.50
python certify.py cifar10 \
    models/cifar10/resnet110/noise_0.50/best.pth.tar 0.50 \
    data/certify/cifar10/resnet110/noise_0.50/test/sigma_0.50 \
    --skip 20 --N 100000 --alpha 0.001 --batch 400 --gpu

# σ = 1.00
python certify.py cifar10 \
    models/cifar10/resnet110/noise_1.00/best.pth.tar 1.00 \
    data/certify/cifar10/resnet110/noise_1.00/test/sigma_1.00 \
    --skip 20 --N 100000 --alpha 0.001 --batch 400 --gpu
```

### 主要认证参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--N0` | 100 | 候选类别选择阶段采样数 |
| `--N` | 100000 | 概率估计阶段采样数 |
| `--alpha` | 0.001 | 失败概率（置信水平 99.9%） |
| `--skip` | 1 | 每隔 skip 张图取一张 |
| `--batch` | 1000 | 单次推理 batch size |

认证输出为 TSV 文件，每行格式：

```
idx    label    predict    radius    correct    time
0      3        3          0.139     1          0:00:17
```

---

## 模型预测

快速评估预测准确率（不计算认证半径，速度更快）：

```bash
python predict.py cifar10 \
    models/cifar10/resnet110/noise_0.25/best.pth.tar 0.25 \
    data/predict/cifar10/resnet110/noise_0.25/test/N_1000 \
    --N 1000 --skip 20 --batch 400 --gpu
```

---

## 结果分析与绘图

认证完成后，运行 analyze.py 生成认证准确率曲线：

```bash
python analyze.py
```

输出图像保存至 `analysis/plots/`，同时生成 PDF（适合论文）和 PNG（适合展示）两种格式。

---

## 实验结果

### 认证准确率对比（CIFAR-10，ResNet-110）

下表中加粗数值为该 σ 对应的最大有效认证半径处的准确率。

**原论文结果（PyTorch）：**

|  | r=0.0 | r=0.25 | r=0.5 | r=0.75 | r=1.0 | r=1.25 | r=1.5 |
|---|---|---|---|---|---|---|---|
| σ=0.12 | **0.83** | 0.60 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| σ=0.25 | 0.77 | **0.61** | 0.42 | 0.25 | 0.00 | 0.00 | 0.00 |
| σ=0.50 | 0.66 | 0.55 | **0.43** | **0.32** | 0.22 | 0.14 | 0.08 |
| σ=1.00 | 0.47 | 0.41 | 0.34 | 0.28 | **0.22** | **0.17** | **0.14** |

**Jittor 复现结果：**

|  | r=0.0 | r=0.25 | r=0.5 | r=0.75 | r=1.0 | r=1.25 | r=1.5 |
|---|---|---|---|---|---|---|---|
| σ=0.12 | **0.796** | 0.560 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| σ=0.25 | 0.750 | **0.602** | 0.442 | 0.276 | 0.000 | 0.000 | 0.000 |
| σ=0.50 | 0.616 | 0.510 | **0.402** | **0.312** | 0.214 | 0.158 | 0.102 |
| σ=1.00 | 0.486 | 0.410 | 0.358 | 0.290 | **0.222** | **0.178** | **0.148** |

复现结果与原论文趋势完全一致：σ 越大，r=0 处准确率越低，但高半径处保持更好的认证准确率，体现了 Randomized Smoothing 鲁棒性与准确率之间的核心权衡关系。数值上略低约 2-4 个百分点，属于正常的复现误差范围（详见下方差异分析）。

### 认证准确率曲线（jittor）

<img src="results/certified_accuracy_cifar10.png" alt="CIFAR-10 vary sigma" style="width:50%;">

### 认证准确率曲线（原论文）

<img src="results/1eafa313-d744-4e09-9411-12dcb8a61f38.png" alt="CIFAR-10 vary sigma" style="width:50%;">

## 与原版实现的差异分析

### 复现误差来源

| 原因 | 影响 |
|------|------|
| 蒙特卡洛采样随机性 | 每次运行结果存在统计波动，±3% 属正常范围 |
| 测试样本抽取（skip=20，500张 vs 论文10000张） | 样本量较小，单个难样本影响更大 |
| 训练收敛程度 | 资源有限情况下训练轮数或超参数略有差异 |
| 框架底层数值精度 | Jittor 与 PyTorch 浮点实现细节不同，经90轮训练后累积 |
| GPU 硬件差异 | 原论文 V100 vs 本复现 RTX 4060 Ti，架构不同影响随机种子行为 |

### Jittor 适配关键改动

| PyTorch 原版 | Jittor 复现 | 说明 |
|---|---|---|
| `torchvision.datasets.CIFAR10()` | 手动 pickle 加载 | Jittor 无 torchvision |
| `forward()` | `execute()` | Jittor 的前向传播命名规范 |
| `loss.backward()` | `optimizer.backward(loss)` | Jittor 反向传播 API |
| `torch.randn_like(x)` | `jt.randn(x.shape)` | Jittor 无 randn_like |
| `nn.utils.clip_grad_norm_()` | 手动遍历 `p.opt_grad()` | Jittor 无封装梯度裁剪 |
| argmax/argsort（GPU端） | `.numpy().argmax()` | 规避 Jittor GPU 算子数值问题 |

---

## 关于 ImageNet 实验

由于以下原因，本次复现未完成 ImageNet 实验：

- **数据规模**：ImageNet 完整训练集约 150GB，下载、解压成本极高
- **训练时间**：原论文在 V100 上训练约 3-5 天，本次复现使用的是NVIDIA RTX 4060 Ti，batch size 受限，时间估计下来需要约2个月。 
- **工程难度**：Jittor 无 ImageNet 加载接口，需手动实现 WordNet ID 到类别标签的映射

CIFAR-10 上的复现已完整验证了算法核心逻辑的正确性。

---

## 引用

```bibtex
@inproceedings{cohen2019certified,
  title     = {Certified Adversarial Robustness via Randomized Smoothing},
  author    = {Cohen, Jeremy M and Rosenfeld, Elan and Kolter, J Zico},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  year      = {2019}
}
```

---

## License

MIT License
