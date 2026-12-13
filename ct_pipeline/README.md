# CT DICOM 数据处理

将 CT DICOM 转为三维影像，利用 TotalSegmentator 分割椎体，提取 T10–T12 ROI，输出质控表和三视图。原批处理入口保留，web_worker.py 为网页提供单病例适配。

## 环境和外部资产

参考环境为 Python 3.10、CPU PyTorch 2.6.0、TotalSegmentator 2.18.0、nnunetv2 2.6.2。完整依赖见 requirements.in 和 requirements.lock.txt。已安装的环境可直接由 application/pipeline.local.json 引用。

新环境安装示例：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cpu torchvision==0.21.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

分割权重为外部资产。批处理入口的 weights 子命令负责准备到本模块 weights/totalsegmentator/。网页也可引用已有外部目录，其下保留 nnunet/results/Dataset... 层级。完整精度 total 和 vertebrae_body 模型需匹配配置，已有权重可离线复用。

## 网页衔接

```text
DICOM 文件夹 / ZIP
  → application/dicom_service.py：保存并排队
  → web_worker.py：读取单病例 config.json
  → inventory：识别病例与 CT 序列，必要时等待选择
  → convert：三维转换
  → segment：椎体和椎体主体分割
  → roi：固定空间网格和主体掩膜
  → qc：完整性检查、概览和三视图
  → model_inputs/T10_patch.npy、T11_patch.npy、T12_patch.npy
  → application/prediction_service.py：BMD 回归
  → SQLite 检查与结果归档
```

configs/web.template.json 固定为单病例、CPU、T10–T12、1 mm RAS、96×128×128 网格；线程数由本机配置覆盖。ROI NPZ 包含 HU 和掩膜等字段，适配器把 HU 导出为模型使用的 NPY，每块在回归入口再做 z-score。

每个任务的配置、输入、输出和缓存独立保存在应用忽略的 runtime 目录，不改动原始数据或批处理模板。

```text
runtime/dicom/<任务ID>/
├── task.json                 # 状态、归属和结果
├── input/                    # 本次上传的 DICOM
├── config.json               # 本次处理配置
├── progress.json             # 阶段进度
├── worker.log                # 子进程日志
├── output/                   # 原流水线 inventory / run / cases
├── model_inputs/             # 三个椎体 HU NPY
└── output.json               # 质控、预览路径和输入配置名
```

web_worker.py --job-dir <目录> 由后台启动。退出码：0 可进入回归，10 等待选择序列，20 质控待复核，其余为处理异常。JSON 状态使用原子替换写入，前端通过任务接口轮询。

## 原批处理入口

在本目录执行：

```powershell
.\.venv\Scripts\python.exe ct_pipeline.py check --config configs/test.json
.\.venv\Scripts\python.exe ct_pipeline.py weights
.\.venv\Scripts\python.exe ct_pipeline.py inventory --config configs/test.json
.\.venv\Scripts\python.exe ct_pipeline.py run --config configs/test.json --case <case_id>
.\.venv\Scripts\python.exe ct_pipeline.py summary --config configs/test.json
.\.venv\Scripts\python.exe ct_pipeline.py retry --config configs/test.json
```

实际批处理时复制模板并填写本地路径。full.template.json 保留全量任务原有的范围和启用设置，网页使用独立模板。ct_pipeline.py 默认把权重与缓存定位到本模块目录；网页 worker 使用后台传入的外部权重位置。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

合成测试验证几何、转换、序列选择、分割衔接和 ROI 质控。网页另已完成一例 CT 的上传、分割、三个椎体有效质控、BMD 回归、四张预览和历史归档检查。模型精度评估需配对具体回归权重、预处理配置及独立验证数据。
