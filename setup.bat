@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] Creating virtual environment (.venv) ...
python -m venv .venv
if errorlevel 1 (
  echo Python not found. Install Python 3.12/3.13 from python.org and check "Add python.exe to PATH".
  pause
  exit /b 1
)
echo [2/2] Installing packages (5-10 min) ...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package install failed. See the messages above.
  pause
  exit /b 1
)
echo.
echo Done. Double-click run.bat to start.
echo (Optional) For the local AI coach: install Ollama from ollama.com, then run:  ollama pull qwen3.5:4b
pause
