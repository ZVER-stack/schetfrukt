@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto virtualenv
set "PROJECT_PYTHON=D:\Codex-SchetFrukt-20261204\python\python.exe"
if not exist "%PROJECT_PYTHON%" goto missing
"%PROJECT_PYTHON%" -X utf8 -c "import os,runpy,sys; sys.path.insert(0,os.getcwd()); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')" %*
exit /b %errorlevel%
:virtualenv
".venv\Scripts\python.exe" -X utf8 %*
exit /b %errorlevel%
:missing
echo Run start.cmd to install the project environment, then try again.
exit /b 1
