# 智预骨疏（OsteoPro）

基于胸部 CT 影像的骨质疏松智能预测项目。整体流程：CT DICOM 影像 → 椎体分割与 ROI 提取 → 深度学习建模（分类 / BMD 回归）→ 临床辅助诊断 Web 应用（OsteoPro 骨定量分析站）。

## 目录结构

```text
project01/
├── application/              # OsteoPro Web 应用后端（Flask）+ 前端页面
│   ├── app.py                # Flask 网页、登录、档案与推理服务
│   ├── chat_api.py           # DeepSeek 多轮对话
│   ├── database.py           # SQLite 用户、患者、检查与结果
│   ├── dicom_service.py      # DICOM 接收、后台队列和处理环境衔接
│   ├── dicom_routes.py       # CT 任务、序列选择、重试与预览接口
│   ├── record_service.py     # 患者字段校验与统一预测归档
│   ├── combined_prediction_service.py # 同次输入的 BMD 与三分类联合推理
│   ├── classification_service.py # 三分类权重校验与 CPU 推理
│   ├── dicom.js              # CT 上传、进度、处理记录与预览
│   ├── pipeline.example.json # CT 本机环境配置示例
│   ├── model_arch.py         # 3D ResNet 回归模型（BoneResNet3D_Stronger）
│   ├── index.html            # OsteoPro 前端工作站页面
│   ├── requirements.txt
│   └── run.bat               # Windows 启动脚本
├── ct_pipeline/              # CT DICOM 预处理流水线（纯 CPU）
│   ├── src/ctpipeline/       # convert / segment / roi / qc 四阶段
│   ├── configs/              # test.json、full.template.json
│   ├── web_worker.py         # 网页单病例处理与 NPY 导出
│   ├── scripts/              # 批处理、审核、交付脚本
│   └── tests/
├── classification/           # 当前三分类模型与早期分类实验
│   ├── three_class/          # 当前三分类主线：训练、评估、推理与已训练权重
│   └── transfer_1_6/         # 早期二分类迁移学习实验存档
├── regression/               # BMD 回归实验
│   ├── baseline_cnn/         # 纯 3D ResNet 基线（独立包 bmd_regression，含详细 README）
│   ├── environment/          # 冻结的环境依赖清单
│   └── research/             # 研究性实验（005–007 系列、vertebra_set_bmd 等）
└── test.txt                  # 占位测试文件
```

## 各模块说明

### 1. ct_pipeline — CT 预处理流水线

将 DICOM 序列转换为 NIfTI，用 TotalSegmentator / nnU-Net 分割椎体，按统一几何（96×128×128，1mm 各向同性，RAS 方向）导出包含 HU 和掩膜的 ROI NPZ，并生成质控报告。网页适配器进一步导出回归所需的三个 HU `.npy` 块。**纯 CPU 运行，不接触临床标签、不训练模型。** 环境与网页衔接见 [CT 流水线说明](ct_pipeline/README.md)。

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

### 2. classification — 骨密度报告三分类

当前主线为 [three_class/](classification/three_class/README.md)，直接使用整理后的报告类别：正常、骨量减少、骨质疏松。模型采用共享三维残差编码器与 GroupNorm，读取 T10–T12 的 HU 数组，输出三类得分。

已在 RTX 3080 Ti 上完成两种标签策略、三个随机种子的六次训练。两种策略共用固定验证集和测试集；最终保留确认标签方案的 seed3407、epoch37 权重。42 例独立测试的准确率为 **83.33%**、均衡准确率 **78.20%**、macro F1 **0.7838**、macro OVR AUC **0.9371**。骨质疏松类测试支持数为 5，召回率为 60%；完整分类报告及混淆矩阵见模块报告。

三分类已接入网页的 DICOM 与 NPY 两个入口，与 BMD 回归共用同次上传的 HU 数组，分别按各自训练设置预处理，一次显示 BMD、预测类别和三类得分。分类结果同步进入历史档案、PDF 报告和可选的 AI 解读上下文。也保留独立推理入口：

```bash
cd classification/three_class
python predict.py --checkpoint assets/best_cls_model.pth --t10 /path/T10_patch.npy --t11 /path/T11_patch.npy --t12 /path/T12_patch.npy
```

训练代码、配对实验脚本、模型说明和聚合指标随模块提供，英文混淆矩阵、ROC/AUC 及统计条形图见 [分类图表说明](classification/three_class/reports/figures_paper/README.md)。真实标签和逐患者记录作为私有训练资料保留。`transfer_1_6/` 保存早期二分类迁移学习版本。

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

Flask 提供工作站页面、登录、患者档案、影像推理和 DeepSeek 聊天。

- **CT 自动处理**：导入单患者 DICOM 文件夹或 ZIP，后台完成序列识别、转换、椎体分割、T10–T12 提取、自动质控、BMD 回归和三分类。支持多序列选择、阶段进度、处理记录、失败重试及四张质控预览；通过质控后自动归档。处理环境通过本机 `pipeline.local.json` 配置，可复用既有环境和权重。
- **联合预测后端**：分别加载 `best_model.pth` 与 `classification/three_class/assets/best_cls_model.pth`，返回 BMD（g/cm²）及正常／骨量减少／骨质疏松的类别和得分。`POST /predict` 接收 T10–T12 三个保留 HU 的 `.npy` 块。T 值由已有 DXA 报告选填，未录入时留空；Z 值留空。缺少模型时仍可登录和聊天，预测接口提示所需资产。
- **数据库**：`database.py` 使用 SQLAlchemy 和 SQLite，自动创建 `osteopro.db`。四张表为 `users`、`patients`、`examinations`、`results`。相同病历号可归并到同一患者。删除患者时同时删除相关检查和结果。
  - `POST /api/dicom/tasks`：提交 CT；`GET /api/dicom/tasks/<id>` 查看进度和结果
  - `POST /api/dicom/tasks/<id>/retry`：失败重试或指定候选序列
  - `POST /predict`：NPY 推理并自动落库（患者、检查、结果）
  - `GET /api/history`：历史检查列表（含患者与最新结果）
  - `GET /api/patients`：患者列表（含检查次数、最近 BMD 与分类结果）
  - `DELETE /api/patients/<id>`：删除患者及全部记录
- **登录认证**：`users` 表 + werkzeug 密码哈希 + itsdangerous 签名 token（7 天有效，改密后旧 token 立即失效）。首次运行自动创建管理员 `admin`，随机密码打印在控制台，请登录后修改。角色分 `admin` / `doctor` / `public` 三级：大众用户只能看自己操作产生的记录。
  - `POST /api/login`、`GET /api/me`、`POST /api/change-password`
  - `GET/POST /api/users`、`DELETE /api/users/<id>`（仅 admin，用于账号管理）
  - 聊天、影像和档案接口使用 `Authorization: Bearer <token>`。
- **前端**：打开本地 Flask 页面即可登录、上传模型输入、查看档案并导出 PDF。六个 AI 菜单调用 `/api/chat`，DeepSeek API Key 由后端读取。

本地一次预测的步骤见 [本地联合预测操作说明](application/本地联合预测操作说明.md)；环境安装和 API Key 配置见 [应用说明](application/README.md)。

## 环境要求

- Python 3.10+（各子模块依赖略有差异，以子目录 requirements / pyproject 为准）
- PyTorch：ct_pipeline 与 application 使用 CPU 版；baseline_cnn 参考环境为 PyTorch 2.5.1 + CUDA 12.4（服务器 `.venv`）
- 磁盘：CT 原始数据与中间输出体积较大（DICOM → NIfTI → ROI npy），建议预留充足空间

## 注意事项

- **外部数据与模型资产**：原始 DICOM、真实标签和 BMD 回归权重 `application/best_model.pth` 由本地准备。当前三分类的选定权重和模型说明位于 `classification/three_class/assets/`。
- 全量流水线运行前需按信息说明书完成授权确认（`full.template.json` 中 `scope` / `information_sheet` 字段）。
- `test.txt` 为占位测试文件，无实际用途。
- 仓库提供代码、实验协议、选定三分类模型和聚合结果；医学结论须经临床审核（流水线输出状态 `processing_complete_pending_medical_review`）。
