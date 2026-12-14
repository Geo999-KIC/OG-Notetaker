@echo off
setlocal EnableExtensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

echo ============================================================
echo   Local Meeting Note-Taker - Windows Setup
echo ============================================================
echo Project folder: "%ROOT%"
echo.

set "SYS_PY="
where python >nul 2>&1
if %ERRORLEVEL%==0 (
    python --version >nul 2>&1
    if %ERRORLEVEL%==0 set "SYS_PY=python"
)
if not defined SYS_PY (
    where py >nul 2>&1
    if %ERRORLEVEL%==0 set "SYS_PY=py -3"
)
if not defined SYS_PY (
    echo [ERROR] Python 3.11+ was not found on PATH.
    echo Install Python from https://www.python.org/downloads/ (check "Add Python to PATH") and re-run setup.cmd.
    exit /b 1
)

echo [1/6] Using Python:
%SYS_PY% --version

set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
set "VENV_PYW=%ROOT%\.venv\Scripts\pythonw.exe"

if not exist "%VENV_PY%" (
    echo [2/6] Creating virtual environment in .venv...
    %SYS_PY% -m venv "%ROOT%\.venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
) else (
    echo [2/6] Virtual environment .venv already exists.
)

echo [3/6] Installing core dependencies from requirements.txt...
"%VENV_PY%" -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 (
    echo [ERROR] Failed to install core dependencies.
    exit /b 1
)

echo [4/6] Installing faster-whisper (with automatic Python 3.15 fallback)...
"%VENV_PY%" -m pip install "faster-whisper>=1.1.0" >nul 2>&1
if errorlevel 1 (
    echo   Standard faster-whisper install skipped onnxruntime; installing with --no-deps...
    "%VENV_PY%" -m pip install --no-deps "faster-whisper>=1.1.0"
    if errorlevel 1 (
        echo [ERROR] Failed to install faster-whisper.
        exit /b 1
    )
)

where nvidia-smi >nul 2>&1
if %ERRORLEVEL%==0 (
    nvidia-smi >nul 2>&1
    if %ERRORLEVEL%==0 (
        echo [5/6] NVIDIA GPU detected - installing optional CUDA runtime libraries...
        "%VENV_PY%" -m pip install -r "%ROOT%\requirements-cuda.txt"
    ) else (
        echo [5/6] No active NVIDIA GPU detected - skipping CUDA runtime (CPU fallback ready).
    )
) else (
    echo [5/6] No NVIDIA GPU detected - skipping CUDA runtime (CPU fallback ready).
)

if not exist "%ROOT%\.env" (
    if exist "%ROOT%\.env.example" (
        copy /y "%ROOT%\.env.example" "%ROOT%\.env" >nul
        echo Created .env from .env.example.
    )
) else (
    echo Existing .env preserved.
)

echo [6/6] Creating "Meeting Note-Taker.lnk" desktop/folder shortcut...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut('%ROOT%\Meeting Note-Taker.lnk'); $s.TargetPath = '%VENV_PYW%'; $s.Arguments = '-m meeting_notetaker.tray'; $s.WorkingDirectory = '%ROOT%'; $s.Description = 'Local Meeting Note-Taker (MS Teams & Google Meet)'; $s.Save()"

echo.
echo Running unit tests to verify installation...
pushd "%ROOT%"
"%VENV_PY%" -m unittest discover -s tests -q
set "TEST_EXIT=%ERRORLEVEL%"
popd

if not "%TEST_EXIT%"=="0" (
    echo [WARN] Some unit tests failed. Review the output above.
    exit /b %TEST_EXIT%
)

echo.
echo ============================================================
echo   Setup complete!
echo ============================================================
echo Next steps:
echo   1. Open .env and paste your GEMINI_API_KEY (and optional NOTION_API_KEY + NOTION_DATABASE_ID).
echo   2. Double-click "Meeting Note-Taker.lnk" to launch the Windows System Tray icon.
echo   3. Press Ctrl+Alt+N or left-click the tray icon to start/stop recording!
echo.
endlocal
exit /b 0
