@echo off
REM Ouvre le modeleur anatomique 3D (application locale, sans navigateur), sans console.
REM "MODELEUR_3D.bat console" : garde la console (messages de diagnostic).
cd /d "%~dp0"
if /i "%~1"=="console" (
    chcp 65001 >nul
    title Modeleur anatomique 3D
    ".venv\Scripts\python.exe" -m modeleur %2 %3
    if errorlevel 1 pause
    exit /b
)
start "" ".venv\Scripts\pythonw.exe" -m modeleur %*
