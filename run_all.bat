@echo off
REM Double-click this file to run the whole project and see the results summary.
cd /d "%~dp0"
python src\run_all.py %*
if errorlevel 1 (
  echo.
  echo Something went wrong. If Python packages are missing, run:
  echo     python -m pip install -r requirements.txt
)
echo.
pause
