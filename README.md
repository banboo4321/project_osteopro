# 智预骨疏（OsteoPro）

基于胸部 CT 影像的骨质疏松智能预测项目。整体流程：CT DICOM 影像 → 椎体分割与 ROI 提取 → 深度学习建模（分类 / BMD 回归）→ 临床辅助诊断 Web 应用（OsteoPro 骨定量分析站）。

## 目录结构

```text
project01/
├── application/              # OsteoPro Web 应用后端（Flask）+ 前端页面
│   ├── app.py                # Flask 推理服务（/predict 接口）
│   ├── model_arch.py         # 3D ResNet 回归模型（BoneResNet3D_Stronger）
│   ├── 最新 接入智能体.html    # OsteoPro v8.5 前端工作站页面
│   ├── requirements.txt
│   └── run.bat               # Windows 一键启动脚本（Anaconda osteo 环境）
├── ct_pipeline/              # CT DICOM 预处理流水线（纯 CPU）
│   ├── src/ctpipeline/       # convert / segment / roi / qc 四阶段
│   ├── configs/              # test.json、full.template.json
│   ├── scripts/              # 批处理、审核、交付脚本
│   └── tests/
├── classification/           # 骨质疏松分类实验（迁移学习）
│   └── transfer_1_6/         # 3D ResNet 二分类 + Focal Loss，T10–T12
├── regression/               # BMD 回归实验
│   ├── baseline_cnn/         # 纯 3D ResNet 基线（独立包 bmd_regression，含详细 README）
│   ├── environment/          # 冻结的环境依赖清单
│   └── research/             # 研究性实验（005–007 系列、vertebra_set_bmd 等）
└── test.txt                  # 占位测试文件
```

## 各模块说明

### 1. ct_pipeline — CT 预处理流水线

将 DICOM 序列转换为 NIfTI，用 TotalSegmentator / nnU-Net 分割椎体，按统一几何（96×128×128，1mm 各向同性，RAS 方向）导出 ROI 的 `.npy` 块，并生成质控报告。**纯 CPU 运行，不接触临床标签、不训练模型。**

依赖（`requirements.in`）：torch 2.6.0+cpu、TotalSegmentator 2.18、nnunetv2 2.6.2、SimpleITK、pydicom、nibabel 等。

```bash
cd ct_pipeline
# 安装 CPU 版 torch 后，按 requirements.lock.txt 安装其余依赖

# 环境自检（硬件 + 依赖版本）
python ct_pipeline.py check --config configs/test.json

# 下载分割模型权重
python ct_pipeline.py weights

# 清点输入病例（DICOM → inventory.json）
python ct_pipeline.py inventory --config configs/test.json

# 单病例流水线（convert → segment → roi → qc）
python ct_pipeline.py run --config configs/test.json --case <case_id>

# 汇总各病例状态与 ROI 审核表
python ct_pipeline.py summary --config configs/test.json

# 失败病例重跑
python ct_pipeline.py retry --config configs/test.json

# 合成数据测试
python ct_pipeline.py test
```

配置文件 `configs/full.template.json` 为全量运行模板，`enabled` 默认关闭，需按实际数据路径与信息说明书授权后启用。`scripts/` 下另提供全量批处理、失败审核、交付导出与报告生成等脚本。

### 2. classification — 椎体异常分类（迁移学习）

`transfer_1_6/`：3D ResNet 二分类（正常 / 异常），使用 Focal Loss 处理难样本。输入为 T10–T12 三个椎体的 `.npy` 块，标签由 CSV 中的平均 CT 值阈值（> -1.0 判为正常）生成。

```bash
cd classification/transfer_1_6
python train-1.py     # 训练，输出分类资产（含预测、标签、训练曲线）
python paint.py       # ROC / 混淆矩阵 / Loss 曲线图
python paint2.py      # 高级评估指标图
```

### 3. regression — BMD 回归

#### baseline_cnn（主基线）

可复现的纯 3D 残差 CNN 基线：从胸部 CT 椎体块回归 L1–L4 整体 BMD（g/cm²，单标量）。采用标准 `src/` 包布局，提供 `bmd-regression` 命令行入口（check-config / audit / prepare / train / evaluate）。数据规则、工作流、实验记录与恢复机制详见 [regression/baseline_cnn/README.md](regression/baseline_cnn/README.md)。

```bash
cd regression/baseline_cnn
pip install --no-deps --no-build-isolation -e .
bmd-regression --help

# 完整实验入口（冻结患者清单与划分）
python -u -B scripts/run_experiment.py --config configs/experiment_001.yaml \
  --run-name seed42_20261012_run002
```

#### research（研究性实验）

探索性实验记录，每个目录为独立实验，多数含 `configs/`、`scripts/`、`tests/` 与协议文档：

| 目录 | 内容 |
| --- | --- |
| `experiment_005_v002` | 实验 005 主体（多条件模型对比） |
| `experiment_005_recovery_20261018_v001` | 005 中断后的授权恢复补跑 |
| `experiment_005b_density_20261018_v001` | 密度相关建模 |
| `experiment_005_explainability_20261018_v002` | 可解释性分析 |
| `experiment_006_modelling_v002` | 影像组学 + 冻结深度特征回归建模 |
| `experiment_006_analysis_v001` / `006c_availability` | 006 结果分析、固定可用性门控对照 |
| `experiment_007_v001` / `007b_v001` / `007_analysis_v001` / `007_metadata_v001` | 实验 007 系列（AdaCon、元数据、核心对比） |
| `vertebra_set_bmd` | 椎体集合级 BMD 建模（含对照组配置） |

### 4. application — OsteoPro 应用

Flask 推理服务 + 前端工作站页面：

- **后端**：`app.py` 加载 `best_model.pth`（3D ResNet 回归模型，`model_arch.py`），提供 `POST /predict` 接口。上传 3 个椎体 `.npy` 块，返回 BMD、T 值、Z 值。
- **数据库**：`database.py`（SQLAlchemy + SQLite，`osteopro.db` 自动创建于 application 目录）。三张表：`patients`（患者档案）、`examinations`（检查记录，含 3 个椎体文件名）、`results`（BMD / T / Z / 结论）。病历号相同自动归并到同一患者；删除患者级联删除其检查与结果。
  - `POST /predict`：推理并自动落库（患者、检查、结果）
  - `GET /api/history`：历史检查列表（含患者与最新结果）
  - `GET /api/patients`：患者列表（含检查次数）
  - `DELETE /api/patients/<id>`：删除患者及全部记录
- **登录认证**：`users` 表 + werkzeug 密码哈希 + itsdangerous 签名 token（7 天有效，改密后旧 token 立即失效）。首次运行自动创建管理员 `admin`，随机密码打印在控制台，请登录后修改。角色分 `admin` / `doctor` / `public` 三级：大众用户只能看自己操作产生的记录。
  - `POST /api/login`、`GET /api/me`、`POST /api/change-password`
  - `GET/POST /api/users`、`DELETE /api/users/<id>`（仅 admin，用于账号管理）
  - 除登录外所有接口需 `Authorization: Bearer <token>`
- **前端**：`最新 接入智能体.html`（OsteoPro v8.5 骨科影像数字化工作站），通过 CDN 引入 Tailwind CSS 等静态资源，支持结果导出 PDF。登录表单校验账号密码，token 存 localStorage，刷新自动恢复会话，侧栏支持修改密码与退出。上传面板含姓名/病历号/年龄/性别/骨折史，医生端「患者管理系统」与大众端「历史档案」均从后端数据库读取。

```bash
cd application
pip install -r requirements.txt      # CPU 版 PyTorch + Flask

# 确保 best_model.pth 与 app.py 同目录
run.bat                              # Windows 一键启动（使用 Anaconda osteo 环境）
# 或直接：
python app.py                        # 监听 0.0.0.0:5000
```

## 环境要求

- Python 3.10+（各子模块依赖略有差异，以子目录 requirements / pyproject 为准）
- PyTorch：ct_pipeline 与 application 使用 CPU 版；baseline_cnn 参考环境为 PyTorch 2.5.1 + CUDA 12.4（服务器 `.venv`）
- 磁盘：CT 原始数据与中间输出体积较大（DICOM → NIfTI → ROI npy），建议预留充足空间

## 注意事项

- **数据与权重不在仓库中**：原始 DICOM、标签 Excel、训练好的模型权重（如 `best_model.pth`）均为外部资产，需自行准备或按内部流程获取。
- 全量流水线运行前需按信息说明书完成授权确认（`full.template.json` 中 `scope` / `information_sheet` 字段）。
- `test.txt` 为占位测试文件，无实际用途。
- 仓库仅包含代码与实验协议；医学结论须经临床审核（流水线输出状态 `processing_complete_pending_medical_review`）。
