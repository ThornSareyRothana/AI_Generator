@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup_windows.bat first.
    pause
    exit /b 1
)

set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo Starting Local AI Image Studio on http://localhost:8501 ...
".venv\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
pause
