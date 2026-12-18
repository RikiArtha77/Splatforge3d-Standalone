@echo off

title SplatForge3D Runner

cd /d "%~dp0"

echo ========================================
echo Starting SplatForge3D
echo ========================================

REM ========================================
REM ACTIVATE APP VENV
REM ========================================
if not exist venv\Scripts\activate.bat (
    echo venv not found - run setup.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate

REM ========================================
REM RUN APP
REM ========================================
python -m app.main

if errorlevel 1 pause
