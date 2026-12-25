@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立 Python 虚拟环境 (.venv)...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo [错误] 未找到 Python 3.10+，请先安装 Python 3.12 并勾选 Add Python to PATH。
        pause
        exit /b 1
    )
)

echo [2/3] 正在检查并安装依赖包...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || ".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -m pip install --no-deps -e . -q

echo [3/3] 正在启动 NBA 2K27 实时解说中文字幕 HUD...
".venv\Scripts\python.exe" -m nba2k_subtitles hud
if errorlevel 1 pause
