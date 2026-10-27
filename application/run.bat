@echo off
chcp 65001 >nul
title OsteoPro 骨定量分析站 - 后端运行中

echo --------------------------------------------------
echo       OsteoPro 临床级分析站 - 正在启动服务
echo --------------------------------------------------

:: 1. 环境冲突预防
set KMP_DUPLICATE_LIB_OK=TRUE

:: 2. 激活环境并直接启动 (使用你的 D:\anaconda 路径)
set CONDA_ACTIVATE_PATH=D:\anaconda\Scripts\activate.bat

if exist "%CONDA_ACTIVATE_PATH%" (
    call "%CONDA_ACTIVATE_PATH%" osteo
    echo [OK] 环境已激活，正在加载模型并开启 API 接口...
    :: 使用 start 模式可以让窗口保持开启，或者直接 python 运行
    python app.py
) else (
    echo [错误] 无法找到 Anaconda 路径，请确认 D:\anaconda 是否正确。
    pause
)

:: 如果 python 进程因为意外停止，窗口会停在这里报错而不会闪退
echo --------------------------------------------------
echo [警告] 服务器已停止运行。
pause