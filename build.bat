@echo off
chcp 65001 > nul
:: ============================================
::  AIMediaProcessorPro - EXE 打包脚本
::  需要：D:\Python39_64\python.exe (64位)
:: ============================================

echo ============================================
echo  AIMediaProcessorPro - Build Script
echo ============================================
echo.

set PYTHON=D:\Python39_64\python.exe
set SCRIPT_DIR=%~dp0src
set OUTPUT_DIR=%~dp0release

if not exist "%PYTHON%" (
    echo [ERROR] 未找到 64 位 Python: %PYTHON%
    echo 请安装 Python 3.9 64位 到 D:\Python39_64\
    pause & exit /b 1
)

echo [1] 安装依赖...
"%PYTHON%" -m pip install moviepy opencv-python-headless Pillow numpy transformers torch pyinstaller --quiet
if errorlevel 1 ( echo [WARN] 部分依赖安装失败，继续尝试打包... )

echo.
echo [2] 打包 EXE...
cd /d "%SCRIPT_DIR%"
"%PYTHON%" -m PyInstaller --onefile --windowed ^
    --name=AIMediaProcessorPro ^
    --hidden-import=transformers ^
    --hidden-import=torch ^
    --hidden-import=moviepy ^
    --hidden-import=PIL ^
    --hidden-import=cv2 ^
    --hidden-import=requests ^
    image_processor_gui.py

if errorlevel 1 (
    echo [ERROR] 打包失败！
    pause & exit /b 1
)

echo.
echo [3] 复制到 release/...
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"
copy /Y "%SCRIPT_DIR%\dist\AIMediaProcessorPro.exe" "%OUTPUT_DIR%\AIMediaProcessorPro.exe"

echo.
echo ============================================
echo  打包完成！
echo  输出: %OUTPUT_DIR%\AIMediaProcessorPro.exe
echo ============================================
pause
