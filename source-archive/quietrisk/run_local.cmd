@echo off
cd /d "%~dp0"
set "QR_PY=.venv\Scripts\python.exe"
if not exist "%QR_PY%" set "QR_PY=..\.venv\Scripts\python.exe"
if not exist "%QR_PY%" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
"%QR_PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
pause
