@echo off
rem Demo launcher. Drag a CSV file or folder onto this file, or double-click it and type/drag a path.
rem Runs: py -3.13 src\predict.py <path> ...   (results: output_v2\demo_predict\run_<time>\predictions.csv)
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    py -3.13 src\predict.py --ask
) else (
    py -3.13 src\predict.py %*
)
echo.
pause
