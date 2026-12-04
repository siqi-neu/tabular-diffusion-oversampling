# 生成式过采样的边际收益与失效边界

**基于去噪扩散概率模型的表格不平衡分类研究**

本仓库是一个机器学习课程项目（《机器学习》，2026）的全部代码与实验产物。研究问题很具体：

> 用扩散模型生成少数类样本，相比 SMOTE 这类插值式过采样，**在什么条件下真的更好？收益随合成量、不平衡比、样本量如何变化？什么时候会失效？**

## 1. 项目概览

| | |
|---|---|
| 任务 | 二分类，正类（少数类）识别 |
| 数据 | 3 个真实公开 UCI 数据集，混合类型（数值 + 类别） |
| 方法 | 自实现的表格 DDPM（NumPy，无深度学习框架）+ 6 种经典基线 |
| 评价 | 5 折交叉验证，AUC-PR 为主指标，配对 Wilcoxon 检验 |
| 结论 | 见 [第 5 节](#5-主要结果) |

数据集（全部来自 UCI Machine Learning Repository，脚本自动下载）：

| 数据集 | 样本数 | 特征 | 类别型 | 正类比例 | 天然不平衡比 |
|---|---|---|---|---|---|
| Bank Marketing | 45,211 | 16 | 9 | 11.7% | 7.5 : 1 |
| Adult | 32,561 | 14 | 8 | 24.1% | 3.2 : 1 |
| Default of Credit Card | 30,000 | 23 | 3 | 22.1% | 3.5 : 1 |

## 2. 方法

### 2.1 混合类型编码

- 数值列：z-score → 裁剪到 ±3 → 除以 3，落在 [-1, 1]
- 类别列：one-hot，取值 {0, 1}
- **类型感知解码**：生成样本的数值列按原始范围取整（计数型特征），one-hot 组按 argmax 塌缩为合法类别

编码器**只在训练折上拟合**，避免测试折信息泄漏。

### 2.2 表格扩散模型

`src/diffusion.py` 实现了完整的 DDPM（Ho et al., 2020）：

- 前向：余弦噪声调度，T = 200
- 去噪网络：3 层 MLP（hidden 256）+ 32 维正弦时间嵌入，手写反向传播
- 训练：简化目标 $L_\text{simple}$（预测噪声），Adam，权重 EMA（0.995）
- 采样：DDIM（η=0），50 步；生成后用 argmax 投影保证类别合法

选 NumPy 手写而非 PyTorch，是为了让每一处梯度都可核查（本项目在 CPU 上完成全部实验，单模型训练 40–110 秒）。

### 2.3 对照方法

| 代号 | 说明 |
|---|---|
| `none` | 不做任何处理 |
| `class_weight` | 分类器加类别权重 |
| `ros` | 随机过采样 |
| `smote` | SMOTE（在编码后的矩阵上插值） |
| `smote_repair` | SMOTE + 同一套 argmax 投影（公平对照） |
| `bsmote` | Borderline-SMOTE |
| `adasyn` | ADASYN |
| `diffusion` | 本文方法 |

分类器：逻辑回归（`lr`）、直方图梯度提升树（`hgb`）。

## 3. 目录结构

```
├── data/raw/             # 原始数据（git 忽略，用脚本下载）
├── src/
│   ├── data.py           # 加载、编码、不平衡比构造、分层折
│   ├── diffusion.py      # 表格 DDPM（NumPy）
│   ├── samplers.py       # 基线采样器 + one-hot 投影/合法性
│   ├── evaluate.py       # 指标、单折评估、生成器训练
│   ├── quality.py        # 生成质量：1-NN 两样本、MMD、覆盖率、多样性
│   ├── run_experiments.py# 实验驱动（main / grid / ablation）
│   └── analyze.py        # 汇总表、配对检验、绘图
├── scripts/download_data.sh
├── results/              # 实验输出（git 忽略）
├── figures/              # 图（git 忽略）
└── report/               # 项目报告
```

## 4. 复现

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh

make main        # 主基准：3 数据集 × 5 折 × 8 方法 × 2 分类器（约 35 分钟，CPU）
make grid        # 控制不平衡比 1:25 / 1:100
make ablation    # 生成器设计消融
make figures     # 出图与汇总表
```

所有随机种子固定（折划分 42，生成器 42+fold），结果写入 `results/*.csv`，中断后可续跑。

## 5. 主要结果

（待实验完成后填入，见 `results/summary_main_ap.md`）

## 6. 已知局限

- 仅在表格数据上验证，未涉及图像/文本
- SMOTE 在 one-hot 编码上插值会产生大量非法类别组合（实测合法率约 2%–4%），本文用 `smote_repair` 做了对称处理，但这仍不是最优做法（SMOTENC 更合适）
- 扩散模型在高维（Adult 编码后 108 维）且少数类样本极少时，生成质量明显下降
- 单机 CPU，未做超参搜索；分类器超参固定，未针对每种方法单独调优（这会系统性偏向调参更少的方法）

## 7. 许可

MIT License，见 `LICENSE`。
