@echo off
REM Start the neural-network dashboard and open it in the browser.
cd /d "%~dp0\.."
start "" http://127.0.0.1:8765
.venv\Scripts\python.exe -m viz.server %*
