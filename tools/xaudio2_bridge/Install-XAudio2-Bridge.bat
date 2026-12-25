@echo off
setlocal EnableExtensions
title NBA 2K27 Phase 2 Dry-Stem Bridge - Install

set "SCRIPT_DIR=%~dp0"
set "BRIDGE_DLL=%SCRIPT_DIR%xaudio2_9redist.dll"

if not exist "%BRIDGE_DLL%" goto :err_missing_bridge

set "GAME_DIR="
if not "%~1"=="" set "GAME_DIR=%~1"
if defined GAME_DIR goto :check_dir

for %%D in (G D E F C H) do (
  if not defined GAME_DIR (
    if exist "%%D:\SteamLibrary\steamapps\common\NBA 2K27\data\xaudio2_9redist.dll" set "GAME_DIR=%%D:\SteamLibrary\steamapps\common\NBA 2K27"
  )
)
if defined GAME_DIR goto :confirm_dir
if exist "C:\Program Files (x86)\Steam\steamapps\common\NBA 2K27\data\xaudio2_9redist.dll" set "GAME_DIR=C:\Program Files (x86)\Steam\steamapps\common\NBA 2K27"

if defined GAME_DIR goto :confirm_dir

echo Could not auto-detect NBA 2K27 folder.
set /p "GAME_DIR=Paste NBA 2K27 folder path (e.g. G:\SteamLibrary\steamapps\common\NBA 2K27): "
set "GAME_DIR=%GAME_DIR:"=%"
goto :check_dir

:confirm_dir
echo Detected NBA 2K27 folder:
echo   %GAME_DIR%
echo.

:check_dir
set "DATA_DIR=%GAME_DIR%\data"
set "TARGET_DLL=%DATA_DIR%\xaudio2_9redist.dll"
set "BACKUP_DLL=%DATA_DIR%\xaudio2_9redist_orig.dll"

if not exist "%TARGET_DLL%" goto :err_bad_dir

if exist "%BACKUP_DLL%" goto :already_backed_up

for %%F in ("%TARGET_DLL%") do set "ORIG_SIZE=%%~zF"
if %ORIG_SIZE% LSS 500000 goto :err_not_orig

echo Backing up original Microsoft DLL (%ORIG_SIZE% bytes)...
copy /y "%TARGET_DLL%" "%BACKUP_DLL%" >nul
if errorlevel 1 goto :err_copy_fail
goto :install_bridge

:already_backed_up
echo Original Microsoft backup already exists:
echo   %BACKUP_DLL%
echo Keeping original backup untouched and upgrading bridge DLL...

:install_bridge
echo Installing Phase 2 XAudio2.9 Dry-Stem Bridge DLL...
copy /y "%BRIDGE_DLL%" "%TARGET_DLL%" >nul
if errorlevel 1 goto :err_copy_fail

echo.
echo [OK] Phase 2 XAudio2.9 Dry-Stem Bridge installed!
echo.
echo Usage (OFFLINE / NO-EAC mode ONLY):
echo   1. Launch Launch-2K27-Subtitles.bat (it will listen for the XAudio2 dry-stem pipe automatically).
echo   2. Launch NBA 2K27 in offline mode (without Easy Anti-Cheat).
echo   3. Commentary (S8) and Arena DJ/PA (S5) will stream cleanly with zero crowd noise!
echo   4. Run Uninstall-XAudio2-Bridge.bat anytime to restore 100%% original files.
echo.
pause
exit /b 0

:err_missing_bridge
echo [ERROR] xaudio2_9redist.dll not found next to this script:
echo   %BRIDGE_DLL%
pause
exit /b 1

:err_bad_dir
echo [ERROR] Could not find data\xaudio2_9redist.dll under:
echo   %GAME_DIR%
pause
exit /b 1

:err_not_orig
echo [ERROR] Target xaudio2_9redist.dll is smaller than 500 KB (%ORIG_SIZE% bytes) and no backup exists.
echo Refusing to overwrite in case it is already a proxy DLL.
pause
exit /b 1

:err_copy_fail
echo [ERROR] Failed to copy DLL. Make sure NBA 2K27 is completely closed and try running as Administrator if needed.
pause
exit /b 1
