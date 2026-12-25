@echo off
setlocal EnableExtensions
title NBA 2K27 XAudio2.9 Offline Probe - Install

set "SCRIPT_DIR=%~dp0"
set "PROBE_DLL=%SCRIPT_DIR%xaudio2_9redist.dll"

if not exist "%PROBE_DLL%" goto :err_missing_probe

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
goto :install_probe

:already_backed_up
echo Original backup already exists:
echo   %BACKUP_DLL%
echo Keeping existing original backup untouched.

:install_probe
echo Installing XAudio2.9 probe DLL...
copy /y "%PROBE_DLL%" "%TARGET_DLL%" >nul
if errorlevel 1 goto :err_copy_fail

echo.
echo [OK] XAudio2.9 Offline Probe installed successfully!
echo.
echo Next steps (OFFLINE / NO-EAC mode ONLY):
echo   1. Launch NBA 2K27 in OFFLINE mode (without Easy Anti-Cheat).
echo   2. Start a Quick Game / MyCareer match and play ~2 minutes so commentary speaks.
echo   3. Open Audio Settings once and move Commentary Volume slider (e.g. 100 -^> 50 -^> 100).
echo   4. Exit the game and check these outputs in your NBA 2K27 folder:
echo        %GAME_DIR%\xaudio2_probe.log
echo        %GAME_DIR%\xaudio2_probe_wavs\
echo   5. Run Uninstall-XAudio2-Probe.bat anytime to restore 100%% original files.
echo.
pause
exit /b 0

:err_missing_probe
echo [ERROR] xaudio2_9redist.dll not found next to this script:
echo   %PROBE_DLL%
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
