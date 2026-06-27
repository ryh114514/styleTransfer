@echo off
chcp 65001 >nul
title Neural Style Transfer - Expo Start

:: 映射虚拟盘符避免中文路径导致 Metro 报错
:: "Invalid character in header content [X-React-Native-Project-Root]"
set DRIVE=X:
set PROJ_PATH=%~dp0

echo ========================================
echo   Neural Style Transfer App
echo ========================================
echo.
echo 正在映射虚拟盘符 %DRIVE% ...
subst %DRIVE% "%PROJ_PATH%" 2>nul
if errorlevel 1 (
    echo 警告：虚拟盘符映射失败，可能已被占用或权限不足
    echo 请尝试：subst X: /d  然后重新运行本脚本
    pause
    exit /b 1
)

echo 映射成功！项目路径: %DRIVE%\
echo.
echo 切换到 %DRIVE% ...
%DRIVE%

echo.
echo ========================================
echo 启动 Expo 开发服务器...
echo ========================================
echo.
echo 请用手机 Expo Go 扫码连接
echo 按 Ctrl+C 停止服务
echo.

npx expo start

:: 退出后解除映射
echo.
echo 解除虚拟盘符映射...
subst %DRIVE% /d
pause