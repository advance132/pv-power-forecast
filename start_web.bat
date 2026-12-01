@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

netstat -ano | findstr LISTENING | findstr ":5000 " >nul
if %errorlevel%==0 (
    echo [INFO] Web 服务已在运行: http://127.0.0.1:5000
    start "" http://127.0.0.1:5000
    goto :eof
)

echo [INFO] 正在启动 Web 服务...
start "PV-Web" /min "%PY%" "src\web\app.py"
timeout /t 5 >nul
echo [INFO] 已启动: http://127.0.0.1:5000
start "" http://127.0.0.1:5000
