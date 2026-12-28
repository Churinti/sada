@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"

"%PY%" -c "import uvicorn" >nul 2>&1
if errorlevel 1 (
    echo [SADA] uvicorn nao encontrado.
    echo [SADA] Instale as dependencias: "%PY%" -m pip install -r requirements.txt
    pause
    exit /b 1
)

set "SADA_URL=http://127.0.0.1:8000"
echo [SADA] Iniciando o dashboard em %SADA_URL% ...
start "" cmd /c "timeout /t 3 /nobreak >nul & start %SADA_URL%"
"%PY%" -m uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
