# Chest CT to Lumbar BMD Regression

本工程提供可复现的**纯 3D 残差 CNN 基线**，从胸部 CT 的椎体块预测报告中的 **L1–L4 整体 BMD，一个标量，单位 g/cm²**。不计算四个椎体数值的简单平均，不做四输出回归，不包含注意力、Transformer、对比学习或新的融合算法。

主配置参考旧 `版本迭代/3/3.4/train.py`；另提供旧 `2/2.9-5-fold/train.py` 架构的 T10–T12 配置。它们是基础方法参考，不是已经证明最优的模型。旧结果和必要实现修复见 [版本比对](docs/legacy_comparison.md)。

## 目录

```text
code/
├── configs/                    # YAML：数据、模型、优化、验证参数
│   ├── base.yaml
│   ├── baseline_t6_t12.yaml     # 主基线，参考 3.4
│   └── baseline_t10_t12.yaml    # 对照架构，参考 2.9
├── src/bmd_regression/
│   ├── config.py
│   ├── data/                   # 标签与文件清单、Dataset、患者划分
│   ├── models/                 # 纯 3D ResNet
│   ├── training/               # 训练、评价、断点恢复
│   ├── evaluation/             # 指标与结果图
│   └── utils/                  # 随机状态、版本及实验记录
├── scripts/                    # 薄命令行入口，不重复算法
├── tests/                      # 临时合成数据测试
├── docs/
└── pyproject.toml
```

远程数据保留在 `../data/`，后续实验输出写入 `../outputs/`；工程不复制、重命名、修改或删除原始影像与标签。

## 环境与安装

服务器已有项目环境 `/root/autodl-tmp/bmd_project/.venv`，使用 Python 3.12、PyTorch 2.5.1 + CUDA 12.4。新工程采用标准 `src/` Python 包布局：

```bash
source /root/autodl-tmp/bmd_project/environment/activate.sh
cd /root/autodl-tmp/bmd_project/code
python -m pip install --no-deps --no-build-isolation -e .
bmd-regression --help
```

无需重新下载 PyTorch。Jupyter 使用 `Python (BMD)` 内核；该内核中也可导入 `bmd_regression`。

## 已确定的数据规则

- 目标直接读取 `L1-L4 BMD\n(g/cm²)` 列。报告整体 BMD 和 L1–L4 单椎体均值是不同目标。
- 先检查全部影像来源，再选择实验椎体范围。跨来源重复 ID、同 ID 同位置多文件、报告 BMD/T 值/日期冲突的 ID 整体排除，不自动选择某次检查。
- 完全一致的重复标签可合并为一条训练记录，全部来源和 Excel 行号保留在清单中。
- 没有对应标签、目标不是有限数值、有效椎体不足的 ID 不纳入监督回归；排除原因逐 ID 记录。
- 备注或其他单元格出现“推断”相关文本时只记录原文供审阅；关键词出现并不代表该值确实经过推断，也不代表它影响主 BMD。不从含文字的目标单元格提取数字补造标签。
- 每块尺寸为 `96×128×128`，数组轴为 D,H,W；形状异常或非有限数组报错，不自动拉伸、缩放或重塑。
- 保留旧基线逐块 Z-score 和深度拼接。强度信息局限见版本比对文档；本轮不开展预处理创新。
- 缺失影像通道填零，尺寸来自 YAML；固定位置通道沿用旧基线。`valid_mask` 只用于审计与预测记录，CNN 没有执行掩码融合。
- 只有训练集可随机水平翻转。验证读取完全确定。

## 显式工作流程

**用户已授权完整真实队列实验。主实验入口使用 `configs/experiment_001.yaml`：**

```bash
python -u -B scripts/run_experiment.py --config configs/experiment_001.yaml \
  --run-name seed42_20261012_run002
```

该入口冻结 389 例的患者清单与 272/58/59 训练/验证/内部测试划分，检查全部纳入影像并记录内容 SHA256，运行 50 轮，再用最佳验证权重评价测试集。输出权重、逐例预测、bootstrap 95% CI、仅训练均值基线、学习曲线与 PNG/PDF/SVG 图。数值修正与固定方案详见 [完整实验方案](docs/experiment_001_protocol.md)。以下保留两份旧参考基线的独立用法。

先检查配置或只读查看资格统计：

```bash
bmd-regression check-config --config configs/baseline_t6_t12.yaml
bmd-regression audit --config configs/baseline_t6_t12.yaml
```

确认之后，显式准备病例清单及患者划分。该命令只写新的元数据目录：

```bash
bmd-regression prepare --config configs/baseline_t6_t12.yaml \
  --output ../outputs/prepared/baseline_v3
```

生成 `manifest.csv`、`splits.csv`、`audit.json`、`preparation.json` 和解析后的 YAML。目录存在时拒绝覆盖。先确定可训练病例，再划分患者；同一 ID 不跨训练和验证。

主基线默认 80/20 训练/验证；T10–T12 配置默认五折，但每条训练命令只运行一个明确指定的折，不自动启动全部实验。准备完成后：

```bash
bmd-regression train --config configs/baseline_t6_t12.yaml \
  --manifest ../outputs/prepared/baseline_v3/manifest.csv \
  --splits ../outputs/prepared/baseline_v3/splits.csv --fold 0
```

YAML 的 batch size 暂设 2，而旧 3.4 为 8；当前输入深度已由 64 改为 96，需要在获准小规模试跑后确定真实显存占用。学习率、Huber delta、AdamW、scheduler、随机种子、数据范围均在 YAML 中。不要在 `.py` 中临时修改参数。

## 实验记录与恢复

每次训练创建独立目录，不覆盖已有实验：

```text
outputs/<experiment>/<seed_fold_time>/
├── config.resolved.yaml
├── manifest.csv / splits.csv / preparation.json
├── environment.json / provenance.json
├── history.csv / train.log / status.json
├── validation_predictions.csv / validation_metrics.json
├── figures/
└── checkpoints/
    ├── last.pt                 # 模型、优化器、scheduler、AMP、随机状态及完整历史
    └── best.pt                 # 按验证损失选择的模型，供评价
```

恢复只能从 `last.pt`；配置、患者清单、划分和源码摘要不一致时拒绝恢复。`last.pt` 是原子保存的权威状态，断点时不完整的 best/CSV/JSON 可由它重建。

```bash
bmd-regression train --config configs/baseline_t6_t12.yaml \
  --manifest <准备目录>/manifest.csv --splits <准备目录>/splits.csv \
  --fold 0 --resume <运行目录>/checkpoints/last.pt
```

评价只能使用该 checkpoint 原来的病例清单和折，避免把已训练过的患者误当另一折验证集：

```bash
bmd-regression evaluate --checkpoint <运行目录>/checkpoints/best.pt \
  --manifest <运行目录>/manifest.csv --splits <运行目录>/splits.csv \
  --fold 0 --split val
```

报告 MAE、RMSE、真正的预测 R²、Pearson r；指标未定义时记录 null，不伪造数值。两份参考基线的结果属于**验证结果**。`experiment_001.yaml` 另有冻结的独立内部测试患者，测试评价只允许在完整训练结束后读取最佳验证 checkpoint。内部测试不能称为外部验证。

两份参考 YAML 的椎体范围、病例资格、架构、优化和验证方式不同，不能直接把结果差异归因于某一个模块。正式比较前须共同确认相同合格患者和划分；不合格的旧 manifest 会报错，不静默删除病例。

## 代码验证

```bash
python -B -m unittest discover -s tests -v
```

测试仅在临时目录生成小型假影像/假标签，覆盖 ID、争议病例排除、验证确定性、缺失块、患者泄漏、模型形状、预测 R²、损失加权、断点恢复和来源校验。合成数据的微型优化步骤只是代码检查，不能用于报告模型性能。

记录包含清单、标签来源、配置与源码摘要。完整实验入口额外检查全部纳入 `.npy` 并保存内容哈希，描述训练前输入的内容；未纳入文件不在这项检查范围内。最新授权与方案见 [完整实验方案](docs/experiment_001_protocol.md)。
