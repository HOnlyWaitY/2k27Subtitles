@echo off
setlocal EnableExtensions
title NBA 2K27 XAudio2.9 Offline Probe - Uninstall

set "GAME_DIR="
if not "%~1"=="" set "GAME_DIR=%~1"
if defined GAME_DIR goto :check_dir

for %%D in (G D E F C H) do (
  if not defined GAME_DIR (
    if exist "%%D:\SteamLibrary\steamapps\common\NBA 2K27\data\xaudio2_9redist_orig.dll" set "GAME_DIR=%%D:\SteamLibrary\steamapps\common\NBA 2K27"
  )
)
if defined GAME_DIR goto :check_dir
if exist "C:\Program Files (x86)\Steam\steamapps\common\NBA 2K27\data\xaudio2_9redist_orig.dll" set "GAME_DIR=C:\Program Files (x86)\Steam\steamapps\common\NBA 2K27"

if defined GAME_DIR goto :check_dir

echo Could not auto-detect NBA 2K27 backup DLL.
set /p "GAME_DIR=Paste NBA 2K27 folder path (e.g. G:\SteamLibrary\steamapps\common\NBA 2K27): "
set "GAME_DIR=%GAME_DIR:"=%"

:check_dir
set "DATA_DIR=%GAME_DIR%\data"
set "TARGET_DLL=%DATA_DIR%\xaudio2_9redist.dll"
set "BACKUP_DLL=%DATA_DIR%\xaudio2_9redist_orig.dll"

if not exist "%BACKUP_DLL%" goto :err_no_backup

echo Restoring original Microsoft xaudio2_9redist.dll...
copy /y "%BACKUP_DLL%" "%TARGET_DLL%" >nul
if errorlevel 1 goto :err_restore_fail

del /f /q "%BACKUP_DLL%" >nul 2>&1

echo.
echo [OK] Restored original xaudio2_9redist.dll successfully!
echo Your NBA 2K27 data folder is back to 100%% stock.
echo (Note: xaudio2_probe.log and xaudio2_probe_wavs\ were kept so you can inspect them.)
echo.
pause
exit /b 0

:err_no_backup
echo [INFO] No xaudio2_9redist_orig.dll backup found under:
echo   %DATA_DIR%
echo Nothing to restore.
pause
exit /b 1

:err_restore_fail
echo [ERROR] Could not restore DLL. Make sure NBA 2K27 is completely closed.
pause
exit /b 1
