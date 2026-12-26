@echo off
title Predicta ML Plugin Installer

echo ================================================
echo   PREDICTA ML PLUGIN INSTALLER
echo ================================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found
    echo.
    echo Please install Python 3.7+ from:
    echo https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

REM Run Python installer
python predicta_installer.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Installation failed or cancelled.
    pause
    exit /b 1
)

echo.
echo Installation complete!
pause



