@echo off
title HridyaVayu Clinical Decision Support System
echo ============================================================
echo   HridyaVayu: AI-Powered Asthma Clinical Decision System
echo ============================================================
cd /d "%~dp0"

echo [1] Opening Web Browser to http://127.0.0.1:7860 ...
start "" http://127.0.0.1:7860

echo [2] Starting Flask Server with Python 3.11 Environment...
".\venv311\Scripts\python.exe" app.py
pause
