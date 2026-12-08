@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0live\start_demo.ps1" %*
pause
