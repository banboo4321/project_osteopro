# OsteoPro 本地应用

Flask 提供登录、CT 自动处理、BMD 回归、骨健康三分类、患者档案、报告导出和 DeepSeek 多轮问答。医生与公众均可上传一位患者的 DICOM 文件夹或 ZIP，查看后台进度、椎体预览、BMD 和分类结果。已有 T10、T11、T12 HU NPY 数组也可直接进行双模型预测。当前电脑的直接操作步骤见 [本地联合预测操作说明](本地联合预测操作说明.md)。

## 一、运行方式

应用环境和 CT 分割环境可分别配置。已有环境可以直接复用。新环境在本目录安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-predict.txt
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

将与 model_arch.py 对应的回归权重放为 application/best_model.pth。三分类使用仓库中 classification/three_class/assets/best_cls_model.pth 及配套 model_spec.json，然后启动：

```powershell
# 使用已有环境时，以对应的 python.exe 替换下方解释器。
# 需要 AI 问答时，在同一个终端设置自己的密钥：
$env:DEEPSEEK_API_KEY="填写自己的 API Key"
.\.venv\Scripts\python.exe app.py
```

打开 http://127.0.0.1:5000 。停止服务按 **Ctrl+C**；修改 Python 文件后重新启动，网页缓存可用 Ctrl+F5 刷新。run.bat 优先使用应用目录的 .venv，否则使用 PATH 中的 Python。

首次启动在终端显示管理员 admin 的随机密码；登录后修改密码，并创建医生或公众账号。已有 osteopro.db 时沿用原账号和历史数据。

DeepSeek 默认模型为 deepseek-flash，可用 DEEPSEEK_MODEL 环境变量调整。密钥从进程环境读取，不自动读取 .env。未配置密钥时，CT 处理、预测和档案仍可使用。前端沿用 Tailwind、图标和 PDF 库的 CDN 资源。

## 二、配置 CT 数据处理

分割需要独立 Python 3.10 环境、ct_pipeline 依赖及 TotalSegmentator 权重，见 [CT 流水线说明](../ct_pipeline/README.md)。已部署时直接复用，无需重新安装或复制权重。

将 pipeline.example.json 复制为 pipeline.local.json，填写本机绝对路径：

```json
{
  "python_executable": "D:/envs/ct/Scripts/python.exe",
  "weights_dir": "D:/models/totalsegmentator",
  "threads": 4,
  "timeout_seconds": 3600
}
```

- python_executable：安装 pydicom、SimpleITK、TotalSegmentator 等依赖的解释器。
- weights_dir：TotalSegmentator 根目录，其中保留 nnunet/results/Dataset... 层级。
- threads：CPU 线程数，同一时刻处理一个病例。
- timeout_seconds：单个处理子进程的时限。

环境变量 CT_PIPELINE_PYTHON、CT_PIPELINE_WEIGHTS_DIR 可分别覆盖解释器和权重目录。网页使用 ct_pipeline/configs/web.template.json，采用完整精度的 total 和 vertebrae_body 配置。

pipeline.local.json、运行目录、数据库和回归权重已被 Git 忽略。选定三分类权重及其说明随分类模块提供。换电脑后重新配置对应路径。

## 三、网页操作

1. 登录后填写患者信息，可选填已有 DXA 报告中的 T 值。
2. 点击“导入 DICOM 文件夹”或“导入 DICOM ZIP”，一次提交一位患者的 CT。ZIP 使用普通未加密格式。
3. 后端识别序列并完成转换、分割、T10–T12 提取和质控。存在多个可用序列时，选择一个继续。
4. 页面显示阶段进度；切换页面或刷新后，可从“CT 处理记录”恢复查看。本机后端需持续运行。
5. 三个椎体通过自动质控后，系统生成 BMD（g/cm²）、正常／骨量减少／骨质疏松的预测类别与三类得分、脊柱概览及三个椎体三视图，并统一保存患者、检查和双模型结果。
6. 完整性或分割结果待复核时，页面展示已有预览和具体提示，补充合适影像后重新提交。环境异常或服务重启中断的任务可重试。
7. 可继续进入 AI 解读、患者管理和结构化报告导出。AI 数值上下文由用户主动勾选；原始影像与患者姓名不会自动随问答发送。

“已有 NPY 数组”选择包含 T10、T11、T12 三个三维数组的文件夹，文件名应包含对应椎体名称。数值保留原 HU，系统分别执行回归和分类的数值变换；旧版已映射到 0–1 或 −1–1 的演示数组会提示更换输入。NPY 请求上限 256 MiB；DICOM 文件内容或 ZIP 解压后的总量上限 2 GiB、文件数上限 10000。

## 四、输入与结果约定

网页 CT 配置名为 fixed-grid-96-hu-v1：每个椎体为 float32 HU 数组，形状 96×128×128（D/H/W）、1 mm 各向同性、RAS 方向。ROI NPZ 保留影像和掩膜；网页适配器另外导出三个 HU NPY，交给 combined_prediction_service.py。

- 回归：prediction_service.py 对每块执行 z-score，拼接影像及位置编码两个通道。
- 三分类：classification_service.py 使用选定的三维残差 GroupNorm 模型，将三个块分别三线性缩放到 64×96×96，截断 HU 至 [−1000, 2000] 并映射至 [−1, 1]，输出三类 softmax 得分；最高得分类别为预测结果。
- 两个模型都成功后统一归档。分类权重与 model_spec.json 通过 SHA256、类别顺序和输入配置核对，确保网页和独立 CLI 使用同一模型与变换。

当前 BoneResNet3D_Stronger 通过自适应池化接收该尺寸，保留本地 best_model.pth；新三分类位于 classification/three_class，早期二分类存档于 classification/transfer_1_6。2026-12-14 使用本地一套 233 张 DICOM 完成了自动处理到双模型预测、四张预览与 SQLite 归档的集成检查，保留 HU 的 NPY 入口也已通过。替换回归权重时按对应训练配置核对空间网格、数值变换和网络结构，再评估该版本的预测指标。

BMD 单位按项目约定为 **g/cm²**。T 值来自选填的 DXA 报告，未录入时为 null；Z 值为 null。历史数据库已有数值原样保留，新预测不再使用早期的 (BMD-120)/15 演示公式。

## 五、主要文件与接口

| 文件 | 用途 |
| --- | --- |
| app.py | Flask 入口、登录、账号、患者与 NPY 推理 |
| dicom_routes.py | CT 任务、重试与带权限的预览接口 |
| dicom_service.py | 文件接收、后台队列、处理子进程与结果衔接 |
| record_service.py | 患者字段校验与统一预测归档 |
| prediction_service.py / model_arch.py | 权重加载、归一化与 BMD 回归 |
| classification_service.py | 三分类资产校验、输入变换与 CPU 推理 |
| combined_prediction_service.py | 同一输入的双模型预测与 HU 输入检查 |
| classification_payload.py | 分类字段与得分校验 |
| database.py | SQLite 表与兼容升级 |
| chat_api.py | DeepSeek 问答与数值上下文 |
| index.html / dicom.js | 页面、CT 上传、进度和预览 |
| pipeline.example.json | 本机配置示例 |
| tests/ | 隔离数据库的接口、权限与兼容测试 |

| 接口 | 用途 |
| --- | --- |
| POST /api/login | 登录取得 Bearer 凭证 |
| GET/POST /api/dicom/tasks | 最近 CT 任务 / 创建任务 |
| GET /api/dicom/tasks/<id> | 状态、进度、质控与结果 |
| POST /api/dicom/tasks/<id>/retry | 重试；JSON series_id 指定候选序列 |
| GET /api/dicom/tasks/<id>/previews/<name> | 授权访问 PNG 预览 |
| POST /predict | T10–T12 HU NPY 双模型推理与统一归档 |
| POST /api/chat | 解读与连续追问 |
| GET /api/history、GET /api/patients | 检查历史与患者档案 |
| GET /api/status | 密钥、回归/分类权重文件及 CT 路径配置状态 |

状态接口反映配置与文件是否存在；实际处理和问答由对应请求验证。公众只能访问自己提交的任务，医生和管理员可查看本机全部 CT 任务。影像与中间产物存于 runtime/dicom/<任务ID>/；子进程日志为 worker.log，后台异常日志为 error.log。

OSTEOPRO_DB_PATH、OSTEOPRO_SECRET_PATH、OSTEOPRO_RUNTIME_DIR 可隔离运行数据，默认仍使用应用目录。升级会将旧库 T/Z 列调整为可留空、增加 classification_json 列并保留历史行。旧记录没有分类时显示“未记录”；重新分析后产生含分类的新记录。

## 六、验证与协作

```powershell
python -m pip install pytest
python -m pytest tests -q
```

应用接口与联合预测检查共 32 项通过，使用独立 SQLite 数据库，覆盖上传路径、ZIP 限额、任务归属、序列选择、质控分流、单次归档、HU 输入、旧库升级、分类资产匹配、CLI/网页变换一致性及 AI 分类上下文校验。CT 合成数据测试在 ct_pipeline/tests/；真实 CT 集成检查另需本地影像和权重。

协作时先提交或备份本地改动，再 fetch 并同步目标分支；独立分支开发，检查通过后合入 main 普通推送。源代码、依赖和示例配置进入仓库，本机配置、数据及模型资产留在本地。

参考：[DeepSeek 接口](https://api-docs.deepseek.com/zh-cn/)、[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v280)。
