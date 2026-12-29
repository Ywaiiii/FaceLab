@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set "APP_DIR=%~dp0"
if not defined FACELAB_PY if exist "%APP_DIR%.venv\Scripts\python.exe" set "FACELAB_PY=%APP_DIR%.venv\Scripts\python.exe"
if not defined FACELAB_PY if exist "%APP_DIR%..\GNM\.venv\Scripts\python.exe" set "FACELAB_PY=%APP_DIR%..\GNM\.venv\Scripts\python.exe"
if not defined FACELAB_PY set "FACELAB_PY=python"
cd /d "%APP_DIR%"
echo Starting FaceLab (100%% local browser inference)...
echo Opening http://127.0.0.1:8766
echo Keep this window open while using FaceLab.
start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & start http://127.0.0.1:8766"
"%FACELAB_PY%" -m http.server 8766 --bind 127.0.0.1
pause
