@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto check
if exist "D:\Codex-SchetFrukt-20261204\python\python.exe" goto portable
where py >nul 2>nul
if errorlevel 1 goto python
py -3.12 -m venv .venv
if not errorlevel 1 goto install
:python
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>nul
if errorlevel 1 goto missing
python -m venv .venv
if errorlevel 1 goto failed
:install
if not exist ".venv\temp" mkdir ".venv\temp"
set "TEMP=%~dp0.venv\temp"
set "TMP=%TEMP%"
".venv\Scripts\python.exe" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 goto failed
goto run
:missing
echo Install Python 3.12 x64 first, then run start.cmd again. See README.md.
goto failed
:check
".venv\Scripts\python.exe" -c "import ultralytics, PIL" >nul 2>nul
if errorlevel 1 goto install
:run
".venv\Scripts\python.exe" -X utf8 serve.py --open %*
if errorlevel 1 goto failed
exit /b 0
:portable
call project-python.cmd serve.py --open %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. See the messages above and README.md.
pause
exit /b 1
