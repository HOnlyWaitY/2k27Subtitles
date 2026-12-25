@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || ".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -m pip install --no-deps -e . -q

echo 正在下载 Silero VAD、Parakeet TDT 英文识别模型、llama-server (Vulkan) 与 Qwen2.5-3B 翻译模型...
".venv\Scripts\python.exe" -m nba2k_subtitles download
pause
