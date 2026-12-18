@echo off
cd /d "%~dp0"
curl.exe -fsS -X POST -H "X-Hackflow: desktop" http://127.0.0.1:8000/api/simulation/viewer
if errorlevel 1 pause
