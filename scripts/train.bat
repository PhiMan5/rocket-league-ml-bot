@echo off
REM Train the bot. Extra arguments are passed on, e.g.  scripts\train.bat --fresh
cd /d "%~dp0\.."
.venv\Scripts\python.exe train.py %*
pause
