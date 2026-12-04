@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto virtualenv
goto missing
:virtualenv
".venv\Scripts\python.exe" -X utf8 %*
exit /b %errorlevel%
:missing
echo Run start.cmd to install the project environment, then try again.
exit /b 1
