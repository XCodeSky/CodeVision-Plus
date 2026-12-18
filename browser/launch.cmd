@echo off
setlocal DisableDelayedExpansion
"%~dp0..\.venv\Scripts\python.exe" -I -u "%~dp0host.py" "%~1"
