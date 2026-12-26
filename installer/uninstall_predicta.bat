@echo off
title Uninstall Predicta ML Plugin

echo ================================================
echo   PREDICTA ML PLUGIN - UNINSTALLER
echo ================================================
echo.
echo This will remove:
echo   - Predicta conda environment
echo   - Predicta plugin from Grasshopper
echo   - Predicta data and configuration
echo.

set /p confirm="Are you sure? (yes/no): "
if not "%confirm%"=="yes" (
    echo Uninstall cancelled.
    pause
    exit /b 0
)

echo.
echo Uninstalling Predicta...

REM Remove conda environment
echo Removing conda environment...
conda env remove -n predicta -y

REM Remove plugin
echo Removing plugin...
del "%APPDATA%\Grasshopper\Libraries\Predicta.gha" 2>nul

REM Remove data
echo Removing data and configuration...
rmdir /s /q "%APPDATA%\Predicta" 2>nul

echo.
echo ================================================
echo Uninstall complete!
echo ================================================
pause



