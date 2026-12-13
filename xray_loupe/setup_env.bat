@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set VENV=%~dp0.venv
cd /d "%~dp0.."

rem ---------- ищем Python 3.12 ----------
set PYCMD=
py -3.12 --version >nul 2>nul && set PYCMD=py -3.12
if "%PYCMD%"=="" (
    python --version 2>nul | findstr /b "Python 3.12" >nul && set PYCMD=python
)
if "%PYCMD%"=="" (
    echo [!] Не найден Python 3.12. Установите одним из способов:
    echo     winget install Python.Python.3.12
    echo     или с https://www.python.org/downloads/ ^(галочка "Add python.exe to PATH"^)
    pause
    exit /b 1
)
echo Python найден: %PYCMD%

rem ---------- venv ----------
if not exist "%VENV%" (
    %PYCMD% -m venv "%VENV%" || goto :err
)
call "%VENV%\Scripts\activate.bat"
python -m pip install --upgrade pip || goto :err

rem ---------- PyTorch с CUDA (официальный индекс; PyPI на Windows = CPU-сборка) ----------
python -c "import torch" >nul 2>nul || (
    echo Устанавливаю PyTorch с поддержкой CUDA ^(~2.5 ГБ^)...
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :err
)

echo Устанавливаю остальные зависимости...
python -m pip install -r "%~dp0requirements.txt" || goto :err

echo.
echo ---------- Проверка CUDA ----------
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-режим (медленно)')"
echo.
echo Готово. Запуск программы: run.bat
pause
exit /b 0

:err
echo.
echo [!] Ошибка установки — смотрите текст выше.
pause
exit /b 1