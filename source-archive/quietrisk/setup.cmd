@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 (
  echo Python 3.12 is required. Install it from python.org and retry.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  pause
  exit /b 1
)
echo Setup complete. Run run_local.cmd.
pause
