@echo off
rem Environment disimpan di luar OneDrive supaya tidak ikut tersinkron.
set "VENV=%USERPROFILE%\.venvs\gestur-2d"
cd /d "%~dp0"
if not exist "%VENV%\siap.txt" (
    echo Menyiapkan library, hanya sekali di awal...
    py -3.11 -m venv "%VENV%" || goto gagal
    "%VENV%\Scripts\python.exe" -m pip install -r requirements.txt || goto gagal
    "%VENV%\Scripts\python.exe" -m pip install --no-deps mediapipe==0.10.21 || goto gagal
    echo ok> "%VENV%\siap.txt"
)
"%VENV%\Scripts\python.exe" main.py %* || goto gagal
exit /b 0

:gagal
echo.
echo Gagal dijalankan. Baca pesan di atas.
pause
exit /b 1
