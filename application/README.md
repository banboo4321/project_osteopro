# OsteoPro 网页与 DeepSeek 问答

Flask 同时提供前端网页、账号登录、患者档案、DeepSeek 聊天接口和骨密度模型推理接口。
网页的六个 AI 菜单支持输入问题、连续追问、分模块对话和可选的数值上下文。

## 本地运行聊天

进入本目录，在 PowerShell 中执行（Python 3.10+）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:DEEPSEEK_API_KEY="填写自己的 API Key"
.\.venv\Scripts\python.exe app.py
```

访问 http://127.0.0.1:5000 ，保留终端运行。停止服务按 Ctrl+C。
如果旧版还占用 5000 端口，先在旧版终端按 Ctrl+C。
首次启动时，终端会显示管理员账号 `admin` 和随机密码。用它登录后可在侧栏修改密码。
已有 `osteopro.db` 时沿用原有账号。应用启动时会将旧数据库的 Z 值列升级为可留空，并保留历史记录。
默认模型为 `deepseek-flash`，可通过 `DEEPSEEK_MODEL` 环境变量调整。
本应用不读取 `.env`，密钥只在启动服务的终端中配置，不提交到 GitHub。
前端的样式、图标和 PDF 库通过原有 CDN 加载。

## 文件与接口

| 文件 | 用途 |
| --- | --- |
| `app.py` | Flask 入口和路由 |
| `database.py` | SQLite 中的用户、患者、检查与结果 |
| `index.html` | 网页前端 |
| `chat_api.py` | `/api/chat`，调用 DeepSeek 并处理错误 |
| `prediction_service.py` | `/predict` 使用的模型加载和预处理 |
| `model_arch.py` | 原有三维模型结构 |
| `requirements.txt` | 聊天与网页的依赖 |
| `requirements-predict.txt` | 额外影像依赖；PyTorch 另外安装 |
| `requirements.original.txt` | 原应用依赖清单，保留供参考 |

- `GET /`：网页。
- `POST /api/login`：登录并取得凭证。网页会为聊天、推理和档案请求附上登录凭证。
- `POST /api/chat`：接收 `mode`、`messages` 和可选 `context`，成功返回 `reply`。回答风格由登录账号的角色决定。
- `POST /predict`：通过 `files` 字段上传 T10、T11、T12 各一个预处理后的三维 `.npy` 数组。成功后保存患者、检查和模型结果。
- `GET /api/history`、`GET /api/patients`：读取检查历史和患者档案。
- `GET /api/status`：登录后检查 API Key 是否配置、模型权重文件是否存在。

聊天记录保存在当前网页内存中，保留最近 10 轮并限制总长度，刷新后清空。
默认只发送聊天文本。主动勾选后才附带本次模型数值，姓名和影像文件不会自动随聊天发送。

## 影像推理的额外条件

聊天无需 PyTorch 和影像权重。需要影像推理时，将匹配模型结构的 `best_model.pth` 放到本目录，
并在同一环境安装：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-predict.txt
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

这是 CPU 安装示例，GPU 环境请按实际 CUDA 版本调整。
本模块不直接处理 DICOM；需由预处理流程先生成符合原模型输入要求的 `.npy` 文件。
缺少权重时 `/predict` 返回 503，聊天仍可运行，不会用随机初始化模型输出结果。

T 值沿用原项目固定公式 `(BMD-120)/15`，仅作明确标记的演示估算，接口返回
`t_score_is_estimate: true`；没有可靠依据的 Z 值返回 null。
单位、模型校准与临床性能仍需由模型负责人核实，数值不能直接作为诊断依据。

## 继续开发

修改 `index.html` 调整页面和交互，修改 `chat_api.py` 调整问答模块及模型请求。
当前启动关闭了自动重载，修改后需停止并重新运行 `app.py` 才能加载最新代码。
页面仍显示旧内容时，在浏览器按 Ctrl+F5 强制刷新。

本应用只监听本机，用于本地开发与接入验证。正式部署需配置真实登录、用户调用限额和正式服务。
不要提交密钥、本机 `.venv`、缓存、患者数据或模型权重。

参考：[DeepSeek 官方接口](https://api-docs.deepseek.com/zh-cn/)、
[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v280)。
