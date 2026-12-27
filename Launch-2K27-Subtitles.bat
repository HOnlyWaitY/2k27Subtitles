@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_CMD="
py -3.12 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.12" && goto :run
py -3.11 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.11" && goto :run
py -3.10 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.10" && goto :run
python -c "import sys" >nul 2>nul && set "PY_CMD=python" && goto :run

echo [ERROR] Python 3.10-3.12 not found.
echo Please install Python 3.12 64-bit and check "Add Python to PATH".
pause
exit /b 1

:run
set "ARG1=%~1"
if "%ARG1%"=="" (
    %PY_CMD% "%~dp0scripts\bootstrap.py" hud
) else (
    %PY_CMD% "%~dp0scripts\bootstrap.py" %*
)
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Exited with code %EXIT_CODE%. See messages above.
    pause
    exit /b %EXIT_CODE%
)
