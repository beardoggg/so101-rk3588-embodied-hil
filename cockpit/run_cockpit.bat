@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo [SO-ARM101 Cockpit] Launching 3-Mode RK3588 HIL Web Cockpit on http://127.0.0.1:8000 ...
.venv\Scripts\python.exe -m cockpit.server --host 127.0.0.1 --port 8000 --board_host 192.168.66.2 --act_core 2
pause
