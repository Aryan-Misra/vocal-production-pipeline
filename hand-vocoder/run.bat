@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe hand_vocoder.py %*
pause
