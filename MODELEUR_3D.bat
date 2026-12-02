@echo off
REM Ouvre le modeleur anatomique 3D parametrique (application locale, sans navigateur).
chcp 65001 >nul
title Modeleur anatomique 3D
cd /d "%~dp0"
".venv\Scripts\python.exe" -m modeleur %*
if errorlevel 1 pause
