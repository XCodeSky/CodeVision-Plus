@echo off
setlocal DisableDelayedExpansion
if not exist "%~dp0..\.venv\Scripts\python.exe" (
    echo Could not find the Plus Python environment. See browser\README.md.
    pause
    exit /b 1
)
"%~dp0..\.venv\Scripts\python.exe" -I "%~dp0register.py"
if errorlevel 1 (
    pause
    exit /b 1
)
start "" explorer.exe "%~dp0extension"
pause
