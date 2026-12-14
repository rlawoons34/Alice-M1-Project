@echo off
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -B -X utf8 "%~dp0main.py" %*
) else (
    where python3.14.exe >nul 2>nul
    if errorlevel 1 (
        python.exe -B -X utf8 "%~dp0main.py" %*
    ) else (
        python3.14.exe -B -X utf8 "%~dp0main.py" %*
    )
)
exit /b %errorlevel%
