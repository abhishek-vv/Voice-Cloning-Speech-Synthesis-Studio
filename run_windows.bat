@echo off
REM Double-click to start the studio (demo mode). For real cloning: run_windows.bat --real
cd /d "%~dp0"
where py >nul 2>nul && (py -3 run.py %*) || (python run.py %*)
pause
