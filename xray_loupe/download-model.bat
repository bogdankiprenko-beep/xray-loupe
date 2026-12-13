@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set VENV=%~dp0.venv
set MODEL_ID=Qwen/Qwen3-VL-2B-Instruct
set DEST=%~dp0..\models\Qwen3-VL-2B-Instruct
cd /d "%~dp0.."

rem ============================================================
rem  Загрузка модели консультанта в ЛОКАЛЬНУЮ папку проекта.
rem  Нужен интернет. Запускается ОДИН раз (или для обновления).
rem  После этого папку проекта можно переносить — консультант
rem  будет работать без интернета.
rem ============================================================

if not exist "%VENV%\Scripts\python.exe" (
    echo [!] Нет окружения. Сначала запустите setup_env.bat
    pause
    exit /b 1
)

if exist "%DEST%\model.safetensors" (
    echo Модель уже есть в %DEST%
    pause
    exit /b 0
)

echo Скачиваю модель %MODEL_ID% (~4.4 ГБ) в:
echo   %DEST%
echo Это может занять время.
echo.

set DEST_PY=%DEST:\=/%
"%VENV%\Scripts\python.exe" -c "import os; from huggingface_hub import snapshot_download; d=r'%DEST%'; os.makedirs(d, exist_ok=True); sd=snapshot_download('%MODEL_ID%'); import shutil; s=sd; [shutil.copy2(os.path.join(s,f), os.path.join(d,f)) for f in os.listdir(s) if os.path.isfile(os.path.join(s,f))]; print('Готово:', d)" || goto :err

echo.
echo Готово! Модель сохранена в models\Qwen3-VL-2B-Instruct.
pause
exit /b 0

:err
echo.
echo [!] Ошибка загрузки — проверьте интернет и повторите.
pause
exit /b 1