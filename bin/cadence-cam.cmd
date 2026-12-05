@echo off
setlocal
set "REPO_ROOT=%~dp0.."
set "PY_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] Missing cadence-cam virtualenv: "%PY_EXE%" 1>&2
    echo [HINT] Run: uv venv "%REPO_ROOT%\.venv" ^&^& uv pip install -e "%REPO_ROOT%[dev]" 1>&2
    exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if defined PYTHONPATH (
    set "PYTHONPATH=%REPO_ROOT%\src;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%REPO_ROOT%\src"
)
"%PY_EXE%" -m cadence_cam %*
exit /b %ERRORLEVEL%
