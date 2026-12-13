@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
rem Пакет лежит в этой папке, а запускать его надо из родительской.
set VENV=%~dp0.venv
cd /d "%~dp0.."
if not exist "%VENV%\Scripts\python.exe" (
    echo Сначала запустите setup_env.bat — он создаст окружение.
    pause
    exit /b 1
)
"%VENV%\Scripts\python.exe" -m xray_loupe %*
if errorlevel 1 pause