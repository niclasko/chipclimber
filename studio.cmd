@echo off
title Chipclimber Studio
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\TinyTransformer\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m chipclimber studio
if errorlevel 1 pause
