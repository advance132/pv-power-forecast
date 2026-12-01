@echo off
chcp 65001 >nul
for /f "tokens=5" %%p in ('netstat -ano ^| findstr LISTENING ^| findstr ":5000 "') do (
    taskkill /f /pid %%p >nul 2>&1
)
echo [INFO] 已停止 Web 服务（未找到 PID 则说明未在运行）
pause
