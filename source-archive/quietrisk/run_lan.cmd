@echo off
cd /d "%~dp0"
set "QR_PY=.venv\Scripts\python.exe"
if not exist "%QR_PY%" set "QR_PY=..\.venv\Scripts\python.exe"
if not exist "%QR_PY%" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
echo LAN demo: use this computer's IPv4 address and port 8501.
echo Confirm the network and firewall configuration before the presentation.
"%QR_PY%" -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --browser.gatherUsageStats false
pause
