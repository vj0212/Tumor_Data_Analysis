@echo off
setlocal
cd /d "%~dp0"
python Automation.py %*
exit /b %errorlevel%
