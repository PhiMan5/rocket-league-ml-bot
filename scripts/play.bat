@echo off
REM Start Rocket League with the bot.  scripts\play.bat            (you vs bot)
REM                                    scripts\play.bat psyonix    (bot vs Psyonix bot)
REM                                    scripts\play.bat selfplay   (bot vs bot)
cd /d "%~dp0\.."
.venv\Scripts\python.exe play.py %*
pause
