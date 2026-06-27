@echo off
chcp 65001 >nul
title Neural Style Transfer - Backend Server

set DRIVE=X:
set PROJ_PATH=%~dp0

echo ========================================
echo   Neural Style Transfer Backend
echo ========================================

:: 映射虚拟盘符（与前端的 START.bat 共用同一个 X:）
subst %DRIVE% "%PROJ_PATH%" 2>nul

echo 切换到 %DRIVE%\backend ...
%DRIVE%
cd backend

echo.
echo ========================================
echo 启动 FastAPI 后端服务...
echo ========================================
echo.
echo 服务器地址: http://0.0.0.0:8000
echo WebSocket:   ws://你的IP:8000/ws/style-transfer
echo.
echo 局域网其他设备可访问: http://你的局域网IP:8000
echo 按 Ctrl+C 停止服务
echo.

python main.py --host 0.0.0.0 --port 8000

pause