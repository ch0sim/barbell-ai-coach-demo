@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
echo Starting... the browser will open at http://localhost:8501  (close this window to stop)
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
pause
