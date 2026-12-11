@echo off
rem Double-click to open the AI Video Speed Trap in your browser.
rem Keep this window open while you use the app; close it to stop the app.
title AI Video Speed Trap
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo The project environment is missing. Run setup.ps1 first:
  echo   powershell -ExecutionPolicy Bypass -File .\setup.ps1
  pause
  exit /b 1
)
echo Starting the AI Video Speed Trap ... your browser will open at http://localhost:8502
echo (Close this window to stop the app.)
".venv\Scripts\streamlit.exe" run speed_app.py --server.port 8502 --server.headless false --browser.gatherUsageStats false
pause
